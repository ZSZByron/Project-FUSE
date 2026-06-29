"""
FUSE 自动化标注管线
Step1: 从SMP2020-EWECT按A=C/B抽取候选数据
Step2: 用exp01 best_model对候选数据打伪标签
Step3: 输出带伪标签的CSV供人工审核
"""

import os
from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import sys
import json
import math
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from torch.utils.data import DataLoader
from transformers import BertTokenizer
from functools import partial

FUSE_ROOT = Path(r'H:\AI chat\FUSE')
sys.path.insert(0, str(FUSE_ROOT))

from src.model import MTLBertModel
from src.dataset import MTLDataset, collate_fn


# ============================================================
# 配置
# ============================================================
D = 200  # 目标平衡数
B_FLOOR = 0.1  # F1=0时用0.1替代，避免除以0
A_MAX = 2000  # 单个state最大抽取数

# 当前训练数据中15个state的分布
STATE_COUNTS = {0:1, 1:11, 2:156, 3:19, 4:191, 5:70, 6:7, 7:16, 8:15, 9:92, 10:18, 11:4, 12:39, 13:83, 14:228}

# Per-state F1 (from exp01 validation)
STATE_F1 = {0:0.0, 1:0.0, 2:0.4667, 3:0.0, 4:0.8, 5:0.5, 6:0.0, 7:0.5, 8:0.0, 9:0.72, 10:0.6667, 11:0.0, 12:0.25, 13:0.5263, 14:0.6875}

# State矩阵定义
STATE_NAMES = {}
idx = 0
for intent in ['投诉','咨询','建议','表扬','其它']:
    for emotion in ['正面','中性','负面']:
        STATE_NAMES[idx] = f'{intent},{emotion}'
        idx += 1

# 粗情绪 -> SMP2020 fine emotion labels 映射
COARSE_TO_SMP = {
    '正面': ['happy'],
    '中性': ['neutral'],
    '负面': ['angry', 'fear', 'sad']
}

# fine emotion -> id
EMO2ID = {'angry':0, 'fear':1, 'happy':2, 'neutral':3, 'sad':4, 'surprise':5}
ID2EMO = {v:k for k,v in EMO2ID.items()}
ID2INTENT = {0:'观点-指责',1:'观点-批评',2:'观点-抱怨',3:'观点-赞扬',4:'建议-建议',5:'建议-呼吁',6:'资讯-分享',7:'资讯-推测',8:'资讯-求证',9:'资讯-提问',10:'表达-抒发',11:'表达-吐槽',12:'表达-调侃'}
COARSE_EMO = {'happy':'正面','angry':'负面','fear':'负面','sad':'负面','neutral':'中性','surprise':'中性'}
COARSE_INT = {'观点-指责':'投诉','观点-批评':'投诉','观点-抱怨':'投诉','观点-赞扬':'表扬','建议-建议':'建议','建议-呼吁':'建议','资讯-分享':'咨询','资讯-推测':'咨询','资讯-求证':'咨询','资讯-提问':'咨询','表达-抒发':'其它','表达-吐槽':'其它','表达-调侃':'其它'}

STATE_MATRIX = {}
_si = 0
for _int in ['投诉','咨询','建议','表扬','其它']:
    for _emo in ['正面','中性','负面']:
        STATE_MATRIX[(_int, _emo)] = _si
        _si += 1


def compute_A_values():
    """计算每个state的A值"""
    result = {}
    for sid in range(15):
        cnt = STATE_COUNTS[sid]
        C = max(0, D - cnt)
        B = STATE_F1[sid] if STATE_F1[sid] >= 0.01 else B_FLOOR
        A = math.ceil(C / B) if C > 0 else 0
        A = min(A, A_MAX)
        result[sid] = {'C': C, 'B': B, 'A': A}
    return result


def load_smp2020():
    """加载SMP2020-EWECT全部数据 (usual + virus)"""
    all_data = []
    for fname in ['usual_train.txt', 'virus_train.txt']:
        fpath = Path(r'H:\AI chat\SMP2020-EWECT\train_data') / fname
        with open(fpath, 'r', encoding='utf-8') as f:
            data = json.loads(f.read())
        all_data.extend(data)
    print(f'SMP2020-EWECT loaded: {len(all_data)} total samples')
    return all_data


def stratified_sample(smp_data, A_values):
    """
    按粗情绪分层抽样
    SMP2020有emotion ground truth -> 可以精确按情绪分池
    然后对每个粗情绪池，按各state的A值按比例抽取
    """
    # 按粗情绪分池
    pools = defaultdict(list)
    for item in smp_data:
        label = item['label']  # fine emotion: angry/fear/happy/neutral/sad/surprise
        coarse = COARSE_EMO.get(label, None)
        if coarse:
            pools[coarse].append(item)
    
    print('\n=== SMP2020 情绪池 ===')
    for ce in ['正面','中性','负面']:
        print(f'  {ce}: {len(pools[ce])} 条')
    
    # 对每个state，按其粗情绪从对应池中抽取A条
    # 先按粗情绪聚合需求
    ce_demand = defaultdict(list)
    for sid in range(15):
        name = STATE_NAMES[sid]
        ci, ce = name.split(',')
        A = A_values[sid]['A']
        if A > 0:
            ce_demand[ce].append((sid, A))
    
    sampled = []  # [(sid, smp_item), ...]
    rng = np.random.RandomState(42)
    
    for ce in ['正面','中性','负面']:
        pool = pools[ce]
        demands = ce_demand[ce]
        total_need = sum(a for _, a in demands)
        pool_size = len(pool)
        
        print(f'\n--- {ce}: 池={pool_size}, 总需={total_need} ---')
        
        if total_need > pool_size:
            # 按比例缩减
            ratio = pool_size / total_need
            print(f'  注意: 需求超池，按比例缩减为 {ratio:.2%}')
            demands = [(sid, math.ceil(a * ratio)) for sid, a in demands]
        
        # 从池中随机打乱
        indices = rng.permutation(pool_size).tolist()
        ptr = 0
        
        for sid, a in demands:
            end = min(ptr + a, pool_size)
            for i in range(ptr, end):
                sampled.append((sid, pool[indices[i]]))
            ptr = end
            ci = STATE_NAMES[sid].split(',')[0]
            print(f'  state_{sid} ({STATE_NAMES[sid]}): 抽取 {end-ptr}/{a}')
    
    return sampled


def predict_labels(sampled_data, model, tokenizer, device, batch_size=32):
    """用模型对抽取的数据打伪标签"""
    texts = [item['content'] for _, item in sampled_data]
    sids = [sid for sid, _ in sampled_data]
    
    all_emo_preds = []
    all_int_preds = []
    all_emo_probs = []
    all_int_probs = []
    
    model.eval()
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start+batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors='pt'
            )
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            
            emo_logits = outputs['emotion_logits']
            int_logits = outputs['intent_logits']
            
            emo_probs = torch.softmax(emo_logits, dim=-1)
            int_probs = torch.softmax(int_logits, dim=-1)
            
            all_emo_preds.extend(emo_logits.argmax(dim=-1).cpu().numpy().tolist())
            all_int_preds.extend(int_logits.argmax(dim=-1).cpu().numpy().tolist())
            all_emo_probs.extend(emo_probs.max(dim=-1).values.cpu().numpy().tolist())
            all_int_probs.extend(int_probs.max(dim=-1).values.cpu().numpy().tolist())
    
    results = []
    for i in range(len(texts)):
        sid = sids[i]
        emo_id = all_emo_preds[i]
        int_id = all_int_preds[i]
        emo_conf = all_emo_probs[i]
        int_conf = all_int_probs[i]
        
        pred_emo = ID2EMO[emo_id]
        pred_int = ID2INTENT[int_id]
        pred_ce = COARSE_EMO[pred_emo]
        pred_ci = COARSE_INT[pred_int]
        pred_state = STATE_MATRIX.get((pred_ci, pred_ce), -1)
        
        name_parts = STATE_NAMES[sid].split(',')
        target_ci = name_parts[0]
        target_ce = name_parts[1]
        
        results.append({
            'smp_id': sampled_data[i][1].get('id', i),
            'text': texts[i],
            'smp_label': sampled_data[i][1]['label'],  # SMP2020原始情绪标签
            'target_state_id': sid,
            'target_state': STATE_NAMES[sid],
            'target_coarse_intent': target_ci,
            'target_coarse_emotion': target_ce,
            'pred_emotion': pred_emo,
            'pred_intent': pred_int,
            'pred_state_id': pred_state,
            'pred_state': f'{pred_ci},{pred_ce}',
            'emo_confidence': round(emo_conf, 4),
            'int_confidence': round(int_conf, 4),
            'state_match': pred_state == sid,
        })
    
    return results


def main():
    print('='*70)
    print('FUSE 自动化标注管线')
    print('D=%d, B_FLOOR=%.2f, A_MAX=%d' % (D, B_FLOOR, A_MAX))
    print('='*70)
    
    # Step1: 计算A值
    A_values = compute_A_values()
    print('\n=== A = C/B 计算 ===')
    for sid in range(15):
        av = A_values[sid]
        print('  state_%d (%s): 当前=%d, C=%d, B=%.4f, A=%d' % (
            sid, STATE_NAMES[sid], STATE_COUNTS[sid], av['C'], av['B'], av['A']))
    total_A = sum(av['A'] for av in A_values.values())
    print('  总需抽取: %d' % total_A)
    
    # Step2: 加载SMP2020并分层抽样
    smp_data = load_smp2020()
    sampled = stratified_sample(smp_data, A_values)
    print(f'\n实际抽取: {len(sampled)} 条')
    
    # Step3: 加载模型
    print('\n加载 exp01 best_model ...')
    model_path = Path(r'H:\AI chat\FUSE\_archive\experiments\exp01_eval30_pat3\checkpoints\best_model')
    tokenizer = BertTokenizer.from_pretrained(str(model_path))
    model = MTLBertModel.from_pretrained(
        str(model_path), num_emotions=6, num_intents=13,
        vocab_size=21128, classifier_dropout=0.2, bert_dropout=0.1
    )
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    print(f'模型加载完成, device={device}')
    
    # Step4: 打伪标签
    print('\n打伪标签中 ...')
    results = predict_labels(sampled, model, tokenizer, device)
    
    # Step5: 输出CSV
    df = pd.DataFrame(results)
    output_dir = Path(r'H:\AI chat\FUSE\data\auto_labeled')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 全量输出
    output_path = output_dir / 'auto_labeled_candidates.csv'
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f'\n全量输出: {output_path} ({len(df)} 条)')
    
    # 按state分文件输出（方便人工按类审核）
    for sid in range(15):
        sub = df[df['target_state_id'] == sid]
        if len(sub) > 0:
            state_path = output_dir / f'state_{sid}_{STATE_NAMES[sid].replace(",","_")}.csv'
            sub.to_csv(state_path, index=False, encoding='utf-8-sig')
    
    # 统计
    print('\n=== 输出统计 ===')
    match_count = df['state_match'].sum()
    print(f'总条数: {len(df)}')
    print(f'模型预测state与目标state一致: {match_count} ({match_count/len(df)*100:.1f}%)')
    print(f'不一致: {len(df)-match_count} ({(len(df)-match_count)/len(df)*100:.1f}%)')
    
    print('\n=== 按state统计 ===')
    for sid in range(15):
        sub = df[df['target_state_id'] == sid]
        if len(sub) > 0:
            match = sub['state_match'].sum()
            print('  state_%d (%s): %d条, 匹配=%d (%.0f%%)' % (
                sid, STATE_NAMES[sid], len(sub), match, match/len(sub)*100 if len(sub)>0 else 0))
    
    # 汇总: 高置信度候选
    high_conf = df[(df['emo_confidence'] >= 0.7) & (df['int_confidence'] >= 0.3) & (df['state_match'])]
    hc_path = output_dir / 'high_confidence_candidates.csv'
    high_conf.to_csv(hc_path, index=False, encoding='utf-8-sig')
    print(f'\n高置信+匹配候选: {hc_path} ({len(high_conf)} 条)')


if __name__ == '__main__':
    main()
