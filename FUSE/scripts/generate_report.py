"""Generate final calibration report with all 3 iterations"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import json, random, collections
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, f1_score, confusion_matrix
from datetime import datetime, timezone

SCRIPT_DIR = Path(r'H:\AI chat\FUSE')
OUTPUT_DIR = SCRIPT_DIR / 'data' / 'deepseek_labeled'

ALL_LABELS = [
    '建议-呼吁', '建议-建议', '表达-吐槽', '表达-抒发', '表达-调侃',
    '观点-批评', '观点-抱怨', '观点-指责', '观点-赞扬',
    '资讯-分享', '资讯-推测', '资讯-提问', '资讯-求证'
]

# Load baseline
df = pd.read_csv(str(SCRIPT_DIR / 'data' / 'processed' / 'smp2020_weibo_emotion_intent_1200.csv'))
intent_col = df.columns[3]
text_col = df.columns[1]

# Rebuild calibration set (same seed)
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
true_labels = cal_df[intent_col].tolist()

# Compute metrics for each iteration
prompt_iterations = []

version_info = {
    1: "v1: original prompt (baseline classification standard from label_intent.py)",
    2: "v2: improved classification standard with detailed distinction rules, key edge cases, and baseline-aligned examples",
    3: "v3: same v2 prompt (deepseek_label.py updated with v2 standard, testing consistency)"
}

for v in [1, 2, 3]:
    checkpoint_path = str(OUTPUT_DIR / f'calibration_checkpoint_v{v}.json')
    with open(checkpoint_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    results = data['results']

    pred_labels = [r['label'] for r in results]

    # Compute metrics
    accuracy = sum(1 for t, p in zip(true_labels, pred_labels) if t == p) / len(true_labels)
    f1_macro = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
    per_class = classification_report(true_labels, pred_labels, labels=ALL_LABELS, zero_division=0, output_dict=True)
    cm = confusion_matrix(true_labels, pred_labels, labels=ALL_LABELS)
    report_str = classification_report(true_labels, pred_labels, labels=ALL_LABELS, zero_division=0)

    per_class_metrics = {}
    for label in ALL_LABELS:
        if label in per_class:
            per_class_metrics[label] = {
                'precision': round(per_class[label]['precision'], 4),
                'recall': round(per_class[label]['recall'], 4),
                'f1-score': round(per_class[label]['f1-score'], 4),
                'support': int(per_class[label]['support'])
            }

    # Top confusions
    pairs = []
    for i in range(len(ALL_LABELS)):
        for j in range(len(ALL_LABELS)):
            if i != j and cm[i][j] > 0:
                pairs.append({
                    'true_label': ALL_LABELS[i],
                    'pred_label': ALL_LABELS[j],
                    'count': int(cm[i][j])
                })
    pairs.sort(key=lambda x: x['count'], reverse=True)

    iter_data = {
        'iteration': v,
        'prompt_version': version_info[v],
        'accuracy': round(accuracy, 4),
        'f1_macro': round(f1_macro, 4),
        'per_class_metrics': per_class_metrics,
        'confusion_matrix': cm.tolist(),
        'confusion_matrix_labels': ALL_LABELS,
        'top_confusions': pairs[:10],
        'total_samples': len(true_labels),
        'classification_report_str': report_str
    }
    prompt_iterations.append(iter_data)

    print(f"\n=== Iteration {v} ===")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  F1-macro:  {f1_macro:.4f}")
    print(report_str)

# Select best iteration
best_iter = max(prompt_iterations, key=lambda x: x['f1_macro'])
best_v = best_iter['iteration']

# Build final report
final_report = {
    'accuracy': best_iter['accuracy'],
    'f1_macro': best_iter['f1_macro'],
    'per_class_metrics': best_iter['per_class_metrics'],
    'confusion_matrix': best_iter['confusion_matrix'],
    'confusion_matrix_labels': ALL_LABELS,
    'total_samples': best_iter['total_samples'],
    'target_f1_macro': 0.85,
    'passed': best_iter['f1_macro'] >= 0.85,
    'best_iteration': best_v,
    'prompt_iterations': prompt_iterations,
    'num_iterations': len(prompt_iterations),
    'top_confusions': best_iter['top_confusions'],
    'created_at': datetime.now(timezone.utc).isoformat(),
    'notes': 'After 3 prompt iterations, F1-macro remains below 0.85 target. The baseline labeling conventions show significant ambiguity between adjacent categories (especially 表达-抒发 vs 表达-吐槽 vs 观点-抱怨). USER DECISION REQUIRED on whether to proceed with sub-optimal calibration or adjust the labeling scheme.'
}

# Save report
report_path = str(OUTPUT_DIR / 'calibration_report.json')
with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(final_report, f, ensure_ascii=False, indent=2)
print(f"\nCalibration report saved to {report_path}")
print(f"\nBest iteration: v{best_v} (F1-macro={best_iter['f1_macro']:.4f})")
print(f"Target F1-macro >= 0.85: {'PASSED' if final_report['passed'] else 'NOT MET'}")

# Save best predictions as main file
best_preds_path = str(OUTPUT_DIR / f'calibration_predictions_v{best_v}.jsonl')
main_preds_path = str(OUTPUT_DIR / 'calibration_predictions.jsonl')

# Rebuild predictions JSONL for best iteration
checkpoint_path = str(OUTPUT_DIR / f'calibration_checkpoint_v{best_v}.json')
with open(checkpoint_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
results = data['results']

with open(main_preds_path, 'w', encoding='utf-8') as f:
    for i, (text, true_l, pred) in enumerate(zip(texts, true_labels, results)):
        record = {
            'index': i,
            'text': text,
            'true_label': true_l,
            'pred_label': pred['label'],
            'confidence': pred['confidence'],
            'reasoning': pred['reasoning'],
            'correct': true_l == pred['label']
        }
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
print(f"Predictions saved to {main_preds_path}")
