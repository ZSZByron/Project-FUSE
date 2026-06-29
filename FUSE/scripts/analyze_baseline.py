"""Deep dive into baseline labeling conventions"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import json
import collections
import pandas as pd

# Load baseline
df = pd.read_csv(r'H:\AI chat\FUSE\data\processed\smp2020_weibo_emotion_intent_1200.csv')
intent_col = df.columns[3]
text_col = df.columns[1]

# Load predictions
preds = []
with open(r'H:\AI chat\FUSE\data\deepseek_labeled\calibration_predictions.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        preds.append(json.loads(line))

pred_text_set = set(ex['text'] for ex in preds)

# Show examples of key confused categories from baseline
categories = [
    ('表达-抒发', 15),
    ('表达-吐槽', 10),
    ('观点-抱怨', 10),
    ('观点-赞扬', 10),
    ('资讯-分享', 10),
    ('资讯-提问', 5),
    ('资讯-求证', 5),
    ('建议-建议', 5),
]

for label, n in categories:
    examples = df[df[intent_col] == label][text_col].head(n).tolist()
    # Filter out calibration set examples
    examples = [e for e in examples if e not in pred_text_set]
    print(f"\n=== BASELINE {label} examples (not in calibration set) ===")
    for i, text in enumerate(examples[:5]):
        print(f"  {i+1}. {text[:120]}")
