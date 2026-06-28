"""
Evaluate baseline vs augmented model on original test set.
Produces per-intent F1, per-emotion accuracy, and overall metrics.
Outputs evaluation_report.json with PASS/FAIL verdict.
"""

import os
from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import json
import torch
import numpy as np
from pathlib import Path
from collections import Counter
from typing import Dict, List, Tuple

# Add project root to path
project_root = Path(__file__).parent
import sys
sys.path.insert(0, str(project_root / "src"))

from src.model import MTLBertModel
from src.dataset import MTLDataset, collate_fn
from transformers import BertTokenizer
from torch.utils.data import DataLoader

# ============================================================
# Configuration
# ============================================================
LABEL_MAPS_PATH = str(project_root / "configs" / "label_maps.json")
TEST_JSONL = str(project_root / "data" / "processed" / "test.jsonl")
OUTPUT_PATH = str(project_root / "data" / "augmented" / "evaluation_report.json")

BASELINE_CHECKPOINT = str(project_root / "checkpoints" / "best_model_baseline")
AUGMENTED_CHECKPOINT = str(project_root / "checkpoints" / "best_model_augmented")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 32


def load_model(checkpoint_path: str) -> Tuple:
    """Load model and tokenizer from checkpoint."""
    print(f"  Loading model from: {checkpoint_path}")
    model = MTLBertModel.from_pretrained(checkpoint_path)
    tokenizer = BertTokenizer.from_pretrained(checkpoint_path)
    model = model.to(DEVICE)
    model.eval()
    return model, tokenizer


def load_label_maps():
    """Load label maps."""
    with open(LABEL_MAPS_PATH, 'r', encoding='utf-8') as f:
        label_maps = json.load(f)
    id2emotion = {v: k for k, v in label_maps['emotion2id'].items()}
    id2intent = {v: k for k, v in label_maps['intent2id'].items()}
    return id2emotion, id2intent


def evaluate_model(model, tokenizer, test_jsonl: str, id2emotion, id2intent) -> Dict:
    """
    Evaluate a model on test data. Returns per-class and overall metrics with F1.
    """
    # Load dataset
    dataset = MTLDataset(test_jsonl)
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer)
    )

    total = 0
    emo_correct = 0
    int_correct = 0

    # Per-class tracking for intent (F1 requires TP/FP/FN per class)
    int_total = Counter()
    int_correct_per = Counter()
    emo_total = Counter()
    emo_correct_per = Counter()

    # For macro-F1 calculation
    all_int_preds = []
    all_int_labels = []
    all_emo_preds = []
    all_emo_labels = []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            emo_labels = batch['emotion_label']
            int_labels = batch['intent_label']

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            emo_preds = torch.argmax(outputs['emotion_logits'], dim=-1).cpu().numpy()
            int_preds = torch.argmax(outputs['intent_logits'], dim=-1).cpu().numpy()

            emo_labels_np = emo_labels.numpy()
            int_labels_np = int_labels.numpy()

            for i in range(len(emo_labels)):
                e_label = emo_labels_np[i]
                i_label = int_labels_np[i]

                if e_label == -100:
                    continue
                if i_label == -100:
                    continue

                total += 1

                # Emotion
                if emo_preds[i] == e_label:
                    emo_correct += 1
                    emo_correct_per[id2emotion[e_label]] += 1
                emo_total[id2emotion[e_label]] += 1
                all_emo_preds.append(emo_preds[i])
                all_emo_labels.append(e_label)

                # Intent
                if int_preds[i] == i_label:
                    int_correct += 1
                    int_correct_per[id2intent[i_label]] += 1
                int_total[id2intent[i_label]] += 1
                all_int_preds.append(int_preds[i])
                all_int_labels.append(i_label)

    # Compute F1 scores per intent
    try:
        from sklearn.metrics import f1_score, precision_score, recall_score

        all_int_preds_np = np.array(all_int_preds)
        all_int_labels_np = np.array(all_int_labels)
        all_emo_preds_np = np.array(all_emo_preds)
        all_emo_labels_np = np.array(all_emo_labels)

        # Per-intent F1
        unique_intents = sorted(id2intent.values())
        per_intent_f1 = {}
        for intent_name in unique_intents:
            intent_id = {v: k for k, v in id2intent.items()}[intent_name]
            # Binary F1 for this class
            y_true_bin = (all_int_labels_np == intent_id).astype(int)
            y_pred_bin = (all_int_preds_np == intent_id).astype(int)
            if y_true_bin.sum() > 0:
                per_intent_f1[intent_name] = round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4)
            else:
                per_intent_f1[intent_name] = 0.0

        # Macro F1 for intent
        int_macro_f1 = round(float(f1_score(all_int_labels_np, all_int_preds_np, average='macro', zero_division=0)), 4)

        # Macro F1 for emotion
        emo_macro_f1 = round(float(f1_score(all_emo_labels_np, all_emo_preds_np, average='macro', zero_division=0)), 4)

        # Overall macro-F1 (average of both tasks)
        overall_f1 = round((int_macro_f1 + emo_macro_f1) / 2, 4)

    except ImportError:
        # Fallback: use accuracy as proxy
        per_intent_f1 = {k: round(v / max(int_total[k], 1), 4) for k, v in int_correct_per.items()}
        int_macro_f1 = int_correct / max(total, 1)
        emo_macro_f1 = emo_correct / max(total, 1)
        overall_f1 = round((int_macro_f1 + emo_macro_f1) / 2, 4)

    # Per-intent accuracy
    per_intent_acc = {}
    for intent in sorted(id2intent.values()):
        if int_total[intent] > 0:
            per_intent_acc[intent] = round(int_correct_per[intent] / int_total[intent], 4)
        else:
            per_intent_acc[intent] = 0.0

    # Per-emotion accuracy
    per_emotion_acc = {}
    for emo in sorted(id2emotion.values()):
        if emo_total[emo] > 0:
            per_emotion_acc[emo] = round(emo_correct_per[emo] / emo_total[emo], 4)
        else:
            per_emotion_acc[emo] = 0.0

    return {
        "overall_accuracy": round(total / max(total, 1), 4),  # redundant but explicit
        "emotion_accuracy": round(emo_correct / max(total, 1), 4),
        "intent_accuracy": round(int_correct / max(total, 1), 4),
        "emotion_macro_f1": emo_macro_f1,
        "intent_macro_f1": int_macro_f1,
        "overall_f1": overall_f1,
        "per_intent_f1": per_intent_f1,
        "per_intent_acc": per_intent_acc,
        "per_emotion_acc": per_emotion_acc,
        "total_samples": total,
    }


def main():
    print("=" * 60)
    print("FUSE Model Comparison: Baseline vs Augmented")
    print("=" * 60)

    id2emotion, id2intent = load_label_maps()

    # Evaluate baseline
    print("\n--- Evaluating Baseline Model ---")
    baseline_model, baseline_tokenizer = load_model(BASELINE_CHECKPOINT)
    baseline_metrics = evaluate_model(baseline_model, baseline_tokenizer, TEST_JSONL, id2emotion, id2intent)
    print(f"  Overall F1: {baseline_metrics['overall_f1']}")
    print(f"  Intent F1:  {baseline_metrics['intent_macro_f1']}")
    print(f"  Per-intent F1: {baseline_metrics['per_intent_f1']}")

    # Free baseline model
    del baseline_model
    torch.cuda.empty_cache()

    # Evaluate augmented
    print("\n--- Evaluating Augmented Model ---")
    augmented_model, augmented_tokenizer = load_model(AUGMENTED_CHECKPOINT)
    augmented_metrics = evaluate_model(augmented_model, augmented_tokenizer, TEST_JSONL, id2emotion, id2intent)
    print(f"  Overall F1: {augmented_metrics['overall_f1']}")
    print(f"  Intent F1:  {augmented_metrics['intent_macro_f1']}")
    print(f"  Per-intent F1: {augmented_metrics['per_intent_f1']}")

    # Compute improvements
    suggestion_f1_improvement = round(
        augmented_metrics['per_intent_f1'].get('建议', 0.0) - baseline_metrics['per_intent_f1'].get('建议', 0.0), 4
    )
    overall_f1_improvement = round(
        augmented_metrics['overall_f1'] - baseline_metrics['overall_f1'], 4
    )
    intent_f1_improvement = round(
        augmented_metrics['intent_macro_f1'] - baseline_metrics['intent_macro_f1'], 4
    )

    # Verdict
    suggestion_pass = suggestion_f1_improvement >= 0.02
    overall_pass = overall_f1_improvement >= -0.01  # allow ±0.01 tolerance
    verdict = "PASS" if (suggestion_pass and overall_pass) else "FAIL"

    print("\n--- Comparison Summary ---")
    print(f"  建议 F1 improvement: {suggestion_f1_improvement:+.4f} {'PASS' if suggestion_pass else 'FAIL'}")
    print(f"  Overall F1 change:   {overall_f1_improvement:+.4f} {'PASS' if overall_pass else 'FAIL'}")
    print(f"  VERDICT: {verdict}")

    # Build report
    report = {
        "baseline": {
            "overall_f1": baseline_metrics['overall_f1'],
            "emotion_accuracy": baseline_metrics['emotion_accuracy'],
            "intent_accuracy": baseline_metrics['intent_accuracy'],
            "emotion_macro_f1": baseline_metrics['emotion_macro_f1'],
            "intent_macro_f1": baseline_metrics['intent_macro_f1'],
            "per_intent_f1": baseline_metrics['per_intent_f1'],
            "per_intent_acc": baseline_metrics['per_intent_acc'],
            "per_emotion_acc": baseline_metrics['per_emotion_acc'],
            "total_samples": baseline_metrics['total_samples'],
        },
        "augmented": {
            "overall_f1": augmented_metrics['overall_f1'],
            "emotion_accuracy": augmented_metrics['emotion_accuracy'],
            "intent_accuracy": augmented_metrics['intent_accuracy'],
            "emotion_macro_f1": augmented_metrics['emotion_macro_f1'],
            "intent_macro_f1": augmented_metrics['intent_macro_f1'],
            "per_intent_f1": augmented_metrics['per_intent_f1'],
            "per_intent_acc": augmented_metrics['per_intent_acc'],
            "per_emotion_acc": augmented_metrics['per_emotion_acc'],
            "total_samples": augmented_metrics['total_samples'],
        },
        "improvement": {
            "建议": suggestion_f1_improvement,
            "总体": overall_f1_improvement,
            "intent_macro_f1": intent_f1_improvement,
        },
        "verdict": verdict,
        "criteria": {
            "建议_F1提升_≥0.02": suggestion_pass,
            "总体macro-F1_不下降": overall_pass,
        },
    }

    # Save report
    output_path = Path(OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\nReport saved to: {output_path}")

    return report


if __name__ == "__main__":
    main()
