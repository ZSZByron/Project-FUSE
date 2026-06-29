"""
粗→细意图映射脚本（优化版）
对smp_labeled_raw.csv中的每条数据，应用关键词规则映射细类
"""

import pandas as pd
import json
from typing import Dict, List, Optional, Tuple
from collections import Counter
import re
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

try:
    import jieba
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False


def preprocess_text(text: str, use_jieba: bool = True) -> List[str]:
    """文本预处理，返回分词后的词列表"""
    if pd.isna(text) or text.strip() == "":
        return []

    text = str(text).strip()
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    if JIEBA_AVAILABLE and use_jieba:
        words = list(jieba.cut(text))
    else:
        words = [char for char in text if char.strip()]

    return words


def load_keyword_rules(rules_path: str) -> Dict[str, Dict]:
    """加载关键词规则"""
    with open(rules_path, 'r', encoding='utf-8') as f:
        rules = json.load(f)
    return rules


def load_label_maps(maps_path: str) -> Dict:
    """加载标签映射"""
    with open(maps_path, 'r', encoding='utf-8') as f:
        maps = json.load(f)
    return maps


def get_candidate_fine_intents(coarse_intent_id: int, label_maps: Dict) -> List[str]:
    """根据粗类ID获取候选细类列表"""
    # 特殊处理：intent_id=-100（其它）
    if coarse_intent_id == -100:
        return ["表达-抒发", "表达-调侃"]

    # 特殊处理：intent_id=3（表扬）-> 只有"观点-赞扬"
    if coarse_intent_id == 3:
        return ["观点-赞扬"]

    # 正常粗类ID映射
    coarse_id_to_name = {
        0: "投诉",
        1: "咨询",
        2: "建议",
        3: "表扬",
        4: "其它"
    }

    coarse_name = coarse_id_to_name.get(coarse_intent_id)
    if not coarse_name:
        return []

    # 从fine2coarse_intent_id中找出所有属于该粗类的细类
    fine2coarse_id = label_maps.get('fine2coarse_intent_id', {})
    candidates = []

    for fine_intent, coarse_id in fine2coarse_id.items():
        if coarse_id == coarse_intent_id:
            candidates.append(fine_intent)

    return candidates


def apply_keyword_rules(
    text: str,
    candidate_intents: List[str],
    rules: Dict[str, Dict]
) -> Tuple[Optional[str], int]:
    """在候选细类范围内应用关键词规则"""
    if not candidate_intents:
        return None, 0

    processed_text = ' '.join(preprocess_text(text))
    words = set(preprocess_text(text))

    intent_scores = {}

    for intent in candidate_intents:
        if intent not in rules:
            continue

        rule_data = rules[intent]
        score = 0

        # 短语匹配（更高优先级）
        patterns = rule_data.get('patterns', [])
        for pattern in patterns:
            if pattern in processed_text:
                score += 5

        # 关键词匹配
        keywords = rule_data.get('keywords', [])
        keyword_matches = sum(1 for keyword in keywords if keyword in words)
        score += keyword_matches

        intent_scores[intent] = score

    # 按评分排序
    sorted_intents = sorted(intent_scores.items(), key=lambda x: x[1], reverse=True)

    if sorted_intents and sorted_intents[0][1] > 0:
        return sorted_intents[0]

    return None, 0


def get_default_fine_intent(coarse_intent_id: int, label_maps: Dict) -> str:
    """获取粗类的默认细类"""
    # 返回该粗类的第一个细类作为默认
    candidates = get_candidate_fine_intents(coarse_intent_id, label_maps)
    return candidates[0] if candidates else "未知"


def map_fine_intents(
    input_csv: str,
    output_csv: str,
    rules_path: str,
    maps_path: str
) -> None:
    """执行粗→细意图映射"""
    print("=" * 60)
    print("开始粗→细意图映射")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1] 加载数据...")
    df = pd.read_csv(input_csv, encoding='utf-8')
    total = len(df)
    print(f"    输入数据: {total} 条")

    # 2. 加载规则和映射
    print("\n[2] 加载关键词规则和映射...")
    rules = load_keyword_rules(rules_path)
    label_maps = load_label_maps(maps_path)
    print(f"    规则数量: {len(rules)} 个细类")

    # 3. 初始化列表（比直接操作DataFrame更快）
    fine_intents = []
    mapped_by_list = []

    # 4. 统计变量
    stats = {
        'keyword_mapped': 0,
        'default_mapped': 0,
        'special_mapped': 0,
        'other_keyword_mapped': 0,
        'other_default_mapped': 0,
        'no_candidate': 0
    }

    # 5. 逐条映射
    print("\n[3] 开始逐条映射...")

    for idx in range(total):
        if (idx + 1) % 10000 == 0:
            print(f"    处理进度: {idx + 1}/{total} ({100 * (idx + 1) / total:.1f}%)")

        text = df.at[idx, 'text']
        coarse_intent_id = df.at[idx, 'pred_intent_id']

        # 特殊处理1: intent_id=3（表扬）
        if coarse_intent_id == 3:
            fine_intents.append("观点-赞扬")
            mapped_by_list.append("special_praise")
            stats['special_mapped'] += 1
            continue

        # 特殊处理2: intent_id=-100（其它）
        if coarse_intent_id == -100:
            candidates = ["表达-抒发", "表达-调侃"]
            matched_intent, score = apply_keyword_rules(text, candidates, rules)

            if matched_intent and score > 0:
                fine_intents.append(matched_intent)
                mapped_by_list.append("keyword")
                stats['other_keyword_mapped'] += 1
            else:
                fine_intents.append("表达-抒发")
                mapped_by_list.append("default")
                stats['other_default_mapped'] += 1
            continue

        # 正常处理
        candidates = get_candidate_fine_intents(coarse_intent_id, label_maps)

        if not candidates:
            fine_intents.append("未知")
            mapped_by_list.append("no_candidate")
            stats['no_candidate'] += 1
            continue

        # 应用关键词规则
        matched_intent, score = apply_keyword_rules(text, candidates, rules)

        if matched_intent and score > 0:
            fine_intents.append(matched_intent)
            mapped_by_list.append("keyword")
            stats['keyword_mapped'] += 1
        else:
            default_intent = get_default_fine_intent(coarse_intent_id, label_maps)
            fine_intents.append(default_intent)
            mapped_by_list.append("default")
            stats['default_mapped'] += 1

    print(f"    处理完成: {total}/{total} (100.0%)")

    # 6. 添加新列
    print("\n[4] 添加新列...")
    df['fine_intent'] = fine_intents
    df['fine_intent_mapped_by'] = mapped_by_list

    # 7. 保存结果
    print("\n[5] 保存结果...")
    df.to_csv(output_csv, index=False, encoding='utf-8')
    print(f"    输出文件: {output_csv}")

    # 8. 打印统计
    print("\n" + "=" * 60)
    print("映射统计")
    print("=" * 60)
    print(f"总数据量: {total} 条")
    print(f"  - 关键词映射: {stats['keyword_mapped']} 条 ({100 * stats['keyword_mapped'] / total:.2f}%)")
    print(f"  - 默认映射: {stats['default_mapped']} 条 ({100 * stats['default_mapped'] / total:.2f}%)")
    print(f"  - 表扬直接映射: {stats['special_mapped']} 条 ({100 * stats['special_mapped'] / total:.2f}%)")
    print(f"  - 其它类关键词映射: {stats['other_keyword_mapped']} 条 ({100 * stats['other_keyword_mapped'] / total:.2f}%)")
    print(f"  - 其它类默认映射: {stats['other_default_mapped']} 条 ({100 * stats['other_default_mapped'] / total:.2f}%)")
    print(f"  - 无候选: {stats['no_candidate']} 条 ({100 * stats['no_candidate'] / total:.2f}%)")
    total_keyword = stats['keyword_mapped'] + stats['other_keyword_mapped']
    total_default = stats['default_mapped'] + stats['other_default_mapped']
    print(f"  - 总关键词映射: {total_keyword} 条 ({100 * total_keyword / total:.2f}%)")
    print(f"  - 总默认映射: {total_default} 条 ({100 * total_default / total:.2f}%)")

    # 9. 细类分布
    print("\n" + "=" * 60)
    print("细类分布")
    print("=" * 60)
    fine_counts = df['fine_intent'].value_counts().sort_index()
    for fine_intent, count in fine_counts.items():
        print(f"  {fine_intent}: {count} 条 ({100 * count / total:.2f}%)")

    # 10. 映射方式分布
    print("\n" + "=" * 60)
    print("映射方式分布")
    print("=" * 60)
    method_counts = df['fine_intent_mapped_by'].value_counts()
    for method, count in method_counts.items():
        print(f"  {method}: {count} 条 ({100 * count / total:.2f}%)")

    # 11. 粗类→细类映射分布
    print("\n" + "=" * 60)
    print("粗类→细类映射分布")
    print("=" * 60)
    for coarse_id in sorted(df['pred_intent_id'].unique()):
        if coarse_id == -100:
            coarse_name = "其它"
        else:
            coarse_name = df[df['pred_intent_id'] == coarse_id]['coarse_intent'].iloc[0]
        print(f"\n  [{coarse_id}] {coarse_name}:")
        coarse_df = df[df['pred_intent_id'] == coarse_id]
        fine_dist = coarse_df['fine_intent'].value_counts()
        for fine_intent, count in fine_dist.items():
            print(f"    - {fine_intent}: {count} 条")

    print("\n" + "=" * 60)
    print("映射完成！")
    print("=" * 60)


if __name__ == "__main__":
    # 配置路径
    input_csv = "FUSE/M1_感知层/data/01_labeled/smp_labeled_raw.csv"
    output_csv = "FUSE/M1_感知层/data/01_labeled/smp_labeled_with_fine.csv"
    rules_path = "FUSE/configs/keyword_rules.json"
    maps_path = "FUSE/configs/label_maps.json"

    # 执行映射
    map_fine_intents(input_csv, output_csv, rules_path, maps_path)
