"""
FUSE 自动化标注管线 v2
流程:
  1. 用exp01模型预测SMP2020全部36374条的emotion+intent
  2. 按预测的粗意图(5) x 粗情绪(3) = 15个state分池
  3. 每个state按置信度排序，挑出C条不重复数据 (D=200)
  4. 输出CSV供人工审核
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

# ============================================================
# 映射表
# ============================================================
EMO2ID = {'angry':0, 'fear':1, 'happy':2, 'neutral':3, 'sad':4, 'surprise':5}
ID2EMO = {v:k for k,v in EMO2ID.items()}
ID2INTENT = {0:'观点-指责',1:'观点-批评',2:'观点-抱怨',3:'观点-赞扬',4:'建议-建议',5:'建议-呼吁',6:'资讯-分享',7:'资讯-推测',8:'资讯-求证',9:'资讯-提问',10:'表达-抒发',11:'表达-吐槽',12:'表达-调侃'}
COARSE_EMO = {'happy':'正面','angry':'负面','fear':'负面','sad':'负面','neutral':'中性','surprise':'中性'}
COARSE_INT = {'观点-指责':'投诉','观点-批评':'投诉','观点-抱怨':'投诉','观点-赞扬':'表扬','建议-建议':'建议','建议-呼吁':'建议','资讯-分享':'咨询','资讯-推测':'咨询','资讯-求证':'咨询','资讯-提问':'咨询','表达-抒发':'其它','表达-吐槽':'其它','表达-调侃':'其它'}
STATE_NAMES = {}
STATE_MATRIX = {}
_si = 0
for _int in ['投诉','咨询','建议','表扬','其它']:
    for _emo in ['正面','中性','负面']:
        STATE_NAMES[_si] = f'{_int},{_emo}'
        STATE_MATRIX[(_int, _emo)] = _si
        _si += 1

# ============================================================
# 配置
# ============================================================
D = 200
STATE_COUNTS = {0:1, 1:11, 2:156, 3:19, 4:191, 5:70, 6:7, 7:16, 8:15, 9:92, 10:18, 11:4, 12:39, 13:83, 14:228}

# C = D - 当前数量
C_VALUES = {}
for sid in range(15):
    C_VALUES[sid] = max(0, D - STATE_COUNTS[sid])

BATCH_SIZE = 64


def load_smp2020():
    """加载SMP2020-EWECT全部数据"""
    all_data = []
    for fname in ['usual_train.txt', 'virus_train.txt']:
        fpath = Path(r'H:\AI chat\SMP2020-EWECT\train_data') / fname
        with open(fpath, 'r', encoding='utf-8') as f:
            data = json.loads(f.read())
        all_data.extend(data)
    return all_data


def predict_all(smp_data, model, tokenizer, device):
    """用模型预测全部SMP2020数据的emotion+intent"""
    texts = [item['content'] for item in smp_data]
    smp_labels = [item['label'] for item in smp_data]
    smp_ids = [item.get('id', i) for i, item in enumerate(smp_data)]

    all_emo_preds = []
    all_int_preds = []
    all_emo_probs = []
    all_int_probs = []

    model.eval()
    total = len(texts)
    print(f'预测中: {total}条, batch={BATCH_SIZE}')

    with torch.no_grad():
        for start in range(0, total, BATCH_SIZE):
            if start % 1000 == 0:
                print(f'  进度: {start}/{total} ({start/total*100:.0f}%)')
            end = min(start + BATCH_SIZE, total)
            batch_texts = texts[start:end]
            encoded = tokenizer(
                batch_texts, padding=True, truncation=True,
                max_length=128, return_tensors='pt'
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

    print(f'  完成: {total}/{total} (100%)')

    results = []
    for i in range(total):
        emo_id = all_emo_preds[i]
        int_id = all_int_preds[i]
        pred_emo = ID2EMO[emo_id]
        pred_int = ID2INTENT[int_id]
        pred_ce = COARSE_EMO[pred_emo]
        pred_ci = COARSE_INT[pred_int]
        state_id = STATE_MATRIX.get((pred_ci, pred_ce), -1)

        results.append({
            'smp_id': smp_ids[i],
            'text': texts[i],
            'smp_label': smp_labels[i],
            'smp_coarse_emotion': COARSE_EMO.get(smp_labels[i], ''),
            'pred_emotion': pred_emo,
            'pred_coarse_emotion': pred_ce,
            'pred_intent': pred_int,
            'pred_coarse_intent': pred_ci,
            'pred_state_id': state_id,
            'emo_confidence': round(all_emo_probs[i], 4),
            'int_confidence': round(all_int_probs[i], 4),
            'min_confidence': round(min(all_emo_probs[i], all_int_probs[i]), 4),
        })
    return results


def select_per_state(all_predictions):
    """
    按预测的state分池，每个state按置信度降序，挑C条不重复数据
    """
    # 按pred_state_id分池
    pools = defaultdict(list)
    seen_texts = set()
    for r in all_predictions:
        sid = r['pred_state_id']
        if sid < 0:
            continue
        text_hash = hash(r['text'])
        if text_hash not in seen_texts:
            seen_texts.add(text_hash)
            pools[sid].append(r)

    # 统计预测分布
    print('\n=== 模型预测的state分布 ===')
    for sid in range(15):
        print('  state_%d (%s): %d条' % (sid, STATE_NAMES[sid], len(pools[sid])))
    total_pool = sum(len(v) for v in pools.values())
    print('  总计: %d条 (去重后)' % total_pool)

    # 按置信度排序，每个state挑C条
    selected = []
    shortage = []
    print('\n=== 按C值挑选 ===')
    for sid in range(15):
        C = C_VALUES[sid]
        pool = pools.get(sid, [])
        if C == 0:
            print('  state_%d (%s): C=0, 跳过' % (sid, STATE_NAMES[sid]))
            continue

        # 按min(emo_conf, int_conf)降序排
        pool.sort(key=lambda x: x['min_confidence'], reverse=True)

        pick = pool[:C]
        selected.extend(pick)
        got = len(pick)
        if got < C:
            shortage.append((sid, C, got))

        status = 'OK' if got >= C else '不足!'
        print('  state_%d (%s): 需要=%d, 池有=%d, 挑出=%d [%s]' % (
            sid, STATE_NAMES[sid], C, len(pool), got, status))

    if shortage:
        print('\n=== 不足的state ===')
        for sid, need, got in shortage:
            print('  state_%d (%s): 需%d, 仅%d, 缺%d' % (sid, STATE_NAMES[sid], need, got, need-got))

    return selected


def export_csv(selected):
    """输出CSV"""
    df = pd.DataFrame(selected)
    out = pd.DataFrame({
        '原文': df['text'],
        'SMP情绪标签': df['smp_label'],
        'SMP粗情绪': df['smp_coarse_emotion'],
        '模型预测情绪': df['pred_emotion'],
        '模型预测粗情绪': df['pred_coarse_emotion'],
        '模型预测细意图': df['pred_intent'],
        '模型预测粗意图': df['pred_coarse_intent'],
        '情绪置信度': df['emo_confidence'],
        '意图置信度': df['int_confidence'],
    })

    output_dir = Path(r'H:\AI chat\FUSE\data\auto_labeled')
    output_dir.mkdir(parents=True, exist_ok=True)

    # 全量
    main_path = output_dir / '模型标注_v2_全部.csv'
    out.to_csv(main_path, index=False, encoding='utf-8-sig')
    print('\n输出: %s (%d条)' % (main_path, len(out)))

    # 按state拆分
    for sid in range(15):
        sub = out[out['模型预测粗意图'] + ',' + out['模型预测粗情绪'] == STATE_NAMES[sid]]
        if len(sub) > 0:
            ci, ce = STATE_NAMES[sid].split(',')
            fname = 'state%02d_%s_%s_%d条.csv' % (sid, ci, ce, len(sub))
            sub.to_csv(output_dir / fname, index=False, encoding='utf-8-sig')

    # 统计
    print('\n=== 输出统计 ===')
    print('总条数: %d' % len(out))
    print('\n按state分布:')
    for sid in range(15):
        ci, ce = STATE_NAMES[sid].split(',')
        sub = out[(out['模型预测粗意图'] == ci) & (out['模型预测粗情绪'] == ce)]
        if len(sub) > 0:
            print('  state_%d (%s,%s): %d条' % (sid, ci, ce, len(sub)))
        else:
            print('  state_%d (%s,%s): 0条' % (sid, ci, ce))


def main():
    print('='*60)
    print('FUSE 自动化标注管线 v2')
    print('D=%d, 流程: 全量预测 -> 按预测state分池 -> 按置信度挑C条' % D)
    print('='*60)

    # 1. 加载数据
    smp_data = load_smp2020()
    print('SMP2020 loaded: %d条' % len(smp_data))

    # 2. 加载模型
    print('\n加载模型...')
    model_path = Path(r'H:\AI chat\FUSE\_archive\experiments\exp01_eval30_pat3\checkpoints\best_model')
    tokenizer = BertTokenizer.from_pretrained(str(model_path))
    model = MTLBertModel.from_pretrained(
        str(model_path), num_emotions=6, num_intents=13,
        vocab_size=21128, classifier_dropout=0.2, bert_dropout=0.1
    )
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    print('device=%s' % device)

    # 3. 预测全部
    print('\n=== Step1: 预测全部数据 ===')
    all_preds = predict_all(smp_data, model, tokenizer, device)

    # 4. 按state挑选
    print('\n=== Step2: 按state挑选 ===')
    selected = select_per_state(all_preds)

    # 5. 输出
    print('\n=== Step3: 输出CSV ===')
    export_csv(selected)

    print('\n完成!')


if __name__ == '__main__':
    main()
