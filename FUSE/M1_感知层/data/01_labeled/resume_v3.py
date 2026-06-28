"""Resume v3 calibration from checkpoint"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import asyncio, json, os, random
from pathlib import Path

sys.path.insert(0, r'H:\AI chat\FUSE')
from scripts.deepseek_label import classify_single

SCRIPT_DIR = Path(r'H:\AI chat\FUSE')
OUTPUT_DIR = SCRIPT_DIR / 'data' / 'deepseek_labeled'

checkpoint_path = str(OUTPUT_DIR / 'calibration_checkpoint_v3.json')
with open(checkpoint_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
results = data['results']
start = data['next_index']
print(f'Resuming v3 from {start}/200')

# Load calibration set (same seed)
import pandas as pd
df = pd.read_csv(str(SCRIPT_DIR / 'data' / 'processed' / 'smp2020_weibo_emotion_intent_1200.csv'))
intent_col = df.columns[3]
text_col = df.columns[1]

random.seed(42)
dist = df[intent_col].value_counts()
total = len(df)
n_sample = 200
allocations = {}
for label, count in dist.items():
    allocations[label] = max(2, round(count / total * n_sample))
diff = sum(allocations.values()) - n_sample
sorted_labels = sorted(allocations.keys(), key=lambda l: allocations[l] / max(dist[l] / total, 0.001), reverse=(diff > 0))
for label in sorted_labels:
    if diff == 0:
        break
    if diff > 0 and allocations[label] > 2:
        allocations[label] -= 1
        diff -= 1
    elif diff < 0 and allocations[label] < dist[label]:
        allocations[label] += 1
        diff += 1
sampled_indices = []
for label, k in allocations.items():
    class_indices = df[df[intent_col] == label].index.tolist()
    sampled_indices.extend(random.sample(class_indices, min(k, len(class_indices))))
cal_df = df.loc[sampled_indices].sample(frac=1, random_state=42).reset_index(drop=True)
texts = cal_df[text_col].tolist()

# Label remaining
for i in range(start, len(texts)):
    label_str = f"[{i+1}/200]"
    print(f"  {label_str} Labeling...", end=" ", flush=True)
    result = asyncio.run(classify_single(texts[i]))
    results.append(result)
    pred_label = result["label"]
    conf = result["confidence"]
    print(f"-> {pred_label} (conf={conf})")
    if (i + 1) % 20 == 0:
        with open(checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump({'results': results, 'next_index': i + 1}, f, ensure_ascii=False, indent=2)

with open(checkpoint_path, 'w', encoding='utf-8') as f:
    json.dump({'results': results, 'next_index': 200}, f, ensure_ascii=False, indent=2)
print(f"Done: {len(results)}/200")
