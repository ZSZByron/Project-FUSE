"""Analyze calibration errors - UTF-8 safe"""
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import json
from sklearn.metrics import classification_report, f1_score

preds = []
with open(r'H:\AI chat\FUSE\data\deepseek_labeled\calibration_predictions.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        preds.append(json.loads(line))

true_labels = [p['true_label'] for p in preds]
pred_labels = [p['pred_label'] for p in preds]

all_labels = sorted(set(true_labels + pred_labels))
print("=== SKLEARN CLASSIFICATION REPORT ===")
report = classification_report(true_labels, pred_labels, labels=all_labels, zero_division=0)
print(report)

f1_macro = f1_score(true_labels, pred_labels, average='macro', zero_division=0)
print(f"F1-macro: {f1_macro:.4f}")

# Error analysis
import collections
errors = [p for p in preds if not p['correct']]
error_pairs = collections.Counter((p['true_label'], p['pred_label']) for p in errors)
print("\n=== TOP-15 ERROR PAIRS ===")
for (t, p), count in error_pairs.most_common(15):
    print(f"  {count}: {t} -> {p}")

# Show examples for top error pairs
print("\n=== ERROR EXAMPLES ===")
for (true_l, pred_l), count in error_pairs.most_common(8):
    examples = [p for p in preds if p['true_label'] == true_l and p['pred_label'] == pred_l]
    print(f"\n--- TRUE: {true_l} -> PRED: {pred_l} ({count} errors) ---")
    for ex in examples[:3]:
        text = ex['text'][:100]
        reasoning = ex['reasoning']
        print(f"  Text: {text}")
        print(f"  Reasoning: {reasoning}")
