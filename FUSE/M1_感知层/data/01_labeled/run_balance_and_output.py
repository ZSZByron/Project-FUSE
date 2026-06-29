"""
数据平衡 + 最终输出脚本
功能：
1. 类别平衡 (max/min ≤ 3:1)
2. Train/Val/Test分割 (8:1:1, 按state_id分层)
3. 计算class weights
4. 输出最终数据集

运行方式：
    python run_balance_and_output.py
"""

import json
import sys
from pathlib import Path
from collections import Counter
import random

# 添加FUSE目录到路径
SCRIPT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

# ==================== 配置 ====================
LABELED_DATA_PATH = "FUSE/M1_感知层/data/01_labeled/deepseek/labeled_raw.jsonl"
LABEL_MAPS = "FUSE/configs/label_maps.json"
OUTPUT_DIR = "FUSE/M1_感知层/data/01_labeled/deepseek"

# 平衡参数
MAX_MIN_RATIO = 3.1  # 3:1比例
MIN_CLASS_THRESHOLD = 50  # 少数类阈值
MAX_CLASS_THRESHOLD = 150  # 多数类阈值

def load_data(path: str) -> List[Dict]:
    """加载标注数据"""
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

def load_label_maps(path: str) -> Dict:
    """加载标签映射"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def balance_data(data: List[Dict], label_maps: Dict) -> List[Dict]:
    """平衡数据集"""
    print(f"\n{'='*60}")
    print("开始类别平衡...")
    print(f"{'='*60}")
    
    # 统计当前分布
    intent_dist = Counter(d['fine_intent'] for d in data)
    print(f"当前分布 (13类):")
    for intent, count in intent_dist.most_common():
        print(f"  {intent}: {count} ({count/len(data)*100:.1f}%)")
    
    # 计算目标数量
    min_count = min(intent_dist.values())
    target_max_count = int(min_count * MAX_MIN_RATIO)
    
    print(f"\n平衡策略:")
    print(f"  少数类 (<{MIN_CLASS_THRESHOLD}): 保持全部")
    print(f"  中间类 ({MIN_CLASS_THRESHOLD}-{MAX_CLASS_THRESHOLD}): 保持不变")
    print(f"  多数类 (>{MAX_CLASS_THRESHOLD}): 欠采样到 {target_max_count}")
    print(f"  目标 max/min ≤ {MAX_MIN_RATIO}:1")
    
    balanced_data = []
    
    for intent, count in intent_dist.items():
        intent_data = [d for d in data if d['fine_intent'] == intent]
        
        if count < MIN_CLASS_THRESHOLD:
            # 少数类: 保持全部
            balanced_data.extend(intent_data)
            print(f"  {intent}: {count}条 → {count}条 (保持)")
        elif count > MAX_CLASS_THRESHOLD:
            # 多数类: 欠采样
            n_samples = min(len(intent_data), target_max_count)
            sampled = random.sample(intent_data, n_samples)
            balanced_data.extend(sampled)
            print(f"  {intent}: {count}条 → {n_samples}条 (欠采样)")
        else:
            # 中间类: 保持全部
            balanced_data.extend(intent_data)
            print(f"  {intent}: {count}条 → {count}条 (保持)")
    
    print(f"\n✓ 平衡完成: {len(balanced_data)} 条")
    
    # 验证平衡比例
    new_dist = Counter(d['fine_intent'] for d in balanced_data)
    actual_ratio = max(new_dist.values()) / min(new_dist.values())
    print(f"  实际 max/min = {actual_ratio:.2f}:1")
    
    return balanced_data

def add_mappings(data: List[Dict], label_maps: Dict) -> List[Dict]:
    """添加标签映射"""
    print(f"\n添加标签映射...")
    
    fine2coarse = label_maps['fine2coarse_intent']
    fine2id = label_maps['fine2coarse_intent_id']
    state_matrix = label_maps['state_matrix']
    
    for d in data:
        fine_intent = d['fine_intent']
        
        # 映射到coarse_intent
        d['coarse_intent'] = fine2coarse.get(fine_intent, '表达')
        d['intent_id'] = fine2id.get(fine_intent, 0)
        
        # 映射state_id (基于coarse_intent和emotion推断)
        # 这里需要实际emotion字段，暂时用默认值
        coarse_emotion = 'neutral'
        state_key = (d['coarse_intent'], coarse_emotion)
        d['state_id'] = state_matrix.get(state_key, 8)
        
        # 添加source字段
        d['source'] = 'deepseek_v1'
    
    print(f"✓ 映射完成")
    return data

def split_data(data: List[Dict]) -> tuple:
    """分割train/val/test (8:1:1, 按state_id分层)"""
    print(f"\n{'='*60}")
    print("数据分割 (8:1:1, 按state_id分层)")
    print(f"{'='*60}")
    
    # 按state_id分组
    state_groups = {}
    for d in data:
        state_id = d.get('state_id', 8)
        if state_id not in state_groups:
            state_groups[state_id] = []
        state_groups[state_id].append(d)
    
    # 分割每个组
    train, val, test = [], [], []
    
    for state_id, group in state_groups.items():
        random.shuffle(group)
        n = len(group)
        train_end = int(n * 0.8)
        val_end = train_end + int(n * 0.1)
        
        train.extend(group[:train_end])
        val.extend(group[train_end:val_end])
        test.extend(group[val_end:])
    
    print(f"  Train: {len(train)} ({len(train)/len(data)*100:.1f}%)")
    print(f"  Val: {len(val)} ({len(val)/len(data)*100:.1f}%)")
    print(f"  Test: {len(test)} ({len(test)/len(data)*100:.1f}%)")
    
    # 验证分层
    train_states = Counter(d.get('state_id', 8) for d in train)
    val_states = Counter(d.get('state_id', 8) for d in val)
    test_states = Counter(d.get('state_id', 8) for d in test)
    
    print(f"\nState分布验证:")
    print(f"  Train states: {len(train_states)} unique states")
    print(f"  Val states: {len(val_states)} unique states")
    print(f"  Test states: {len(test_states)} unique states")
    
    return train, val, test

def calculate_class_weights(data: List[Dict]) -> Dict[str, float]:
    """计算class weights (逆频率)"""
    print(f"\n计算class weights...")
    
    intent_counts = Counter(d['fine_intent'] for d in data)
    total = len(data)
    
    weights = {}
    for intent, count in intent_counts.items():
        weights[intent] = total / (13 * count)
    
    print(f"✓ 计算完成: {len(weights)} 个类别的权重")
    return weights

def save_data_split(data: List[Dict], train: List[Dict], val: List[Dict], test: List[Dict], output_dir: str):
    """保存数据分割"""
    output_dir = Path(output_dir)
    
    # 保存最终数据集
    final_file = output_dir / 'final_labeled.jsonl'
    with open(final_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"✓ 保存最终数据集: {final_file} ({len(data)}条)")
    
    # 保存分割
    for name, split_data in [('train', train), ('val', val), ('test', test)]:
        split_file = output_dir / f'{name}.jsonl'
        with open(split_file, 'w', encoding='utf-8') as f:
            for item in split_data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"✓ 保存{name}: {split_file} ({len(split_data)}条)")

def save_balance_report(intent_dist: Counter, weights: Dict, output_dir: str):
    """保存平衡报告"""
    report = {
        'original_distribution': dict(intent_dist),
        'class_weights': weights,
        'max_min_ratio': max(intent_dist.values()) / min(intent_dist.values()),
        'total_samples': sum(intent_dist.values())
    }
    
    report_file = Path(output_dir) / 'balance_report.json'
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    
    print(f"✓ 保存平衡报告: {report_file}")

def main():
    """主流程"""
    print("="*60)
    print("数据平衡 + 最终输出")
    print("="*60)
    
    # 加载数据
    labeled_data = load_data(LABELED_DATA_PATH)
    print(f"✓ 加载数据: {len(labeled_data)} 条")
    
    # 加载标签映射
    label_maps = load_label_maps(LABEL_MAPS)
    
    # 平衡数据
    balanced_data = balance_data(labeled_data, label_maps)
    
    # 添加映射
    balanced_data = add_mappings(balanced_data, label_maps)
    
    # 分割数据
    train, val, test = split_data(balanced_data)
    
    # 计算class weights
    weights = calculate_class_weights(balanced_data)
    
    # 保存结果
    save_data_split(balanced_data, train, val, test, OUTPUT_DIR)
    save_balance_report(Counter(d['fine_intent'] for d in balanced_data), weights, OUTPUT_DIR)
    
    print(f"\n{'='*60}")
    print("平衡 + 输出完成!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()
