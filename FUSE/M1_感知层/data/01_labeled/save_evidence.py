"""Save evidence files for Task 2"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import json, numpy as np
from pathlib import Path

report_path = Path(r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\deepseek\calibration_report.json')
evidence_dir = Path(r'H:\AI chat\.sisyphus\evidence')
evidence_dir.mkdir(parents=True, exist_ok=True)

with open(report_path, 'r', encoding='utf-8') as f:
    report = json.load(f)

# Evidence 1: Calibration report
evidence1 = evidence_dir / 'task-2-calibration-report.json'
with open(evidence1, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"Saved: {evidence1}")

# Evidence 2: Confusion matrix analysis
cm = np.array(report['confusion_matrix'])
labels = report['confusion_matrix_labels']
pairs = []
for i in range(len(labels)):
    for j in range(len(labels)):
        if i != j and cm[i][j] > 0:
            pairs.append({'count': int(cm[i][j]), 'true_label': labels[i], 'pred_label': labels[j]})
pairs.sort(key=lambda x: x['count'], reverse=True)
top3 = pairs[:3]

evidence2_data = {
    'top_3_confused_pairs': top3,
    'total_errors': int(cm.sum() - np.trace(cm))
}
evidence2 = evidence_dir / 'task-2-confusion-matrix.json'
with open(evidence2, 'w', encoding='utf-8') as f:
    json.dump(evidence2_data, f, ensure_ascii=False, indent=2)
print(f"Saved: {evidence2}")

# Evidence 3: Prompt iterations
evidence3_data = {
    'prompt_iterations': [
        {
            'iteration': it['iteration'],
            'f1_macro': it['f1_macro'],
            'accuracy': it['accuracy'],
            'prompt_version': it['prompt_version']
        }
        for it in report['prompt_iterations']
    ],
    'best_iteration': report['best_iteration'],
    'target_met': report['passed'],
    'notes': 'USER DECISION REQUIRED: F1-macro 0.3336 < 0.85 after 3 iterations. Baseline labeling ambiguity is the root cause.'
}
evidence3 = evidence_dir / 'task-2-prompt-iterations.json'
with open(evidence3, 'w', encoding='utf-8') as f:
    json.dump(evidence3_data, f, ensure_ascii=False, indent=2)
print(f"Saved: {evidence3}")

print("\nEvidence files saved successfully")
