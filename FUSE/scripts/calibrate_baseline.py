"""
Task 2: Baseline校准 (金标准验证)
从1200条baseline中分层抽样200条，用DeepSeek标注，计算F1-macro
"""

import os
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import asyncio
import json
import random
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np

# Add FUSE to path
SCRIPT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from scripts.deepseek_label import classify_single, VALID_LABELS, build_system_prompt

# Paths
BASELINE_PATH = SCRIPT_DIR / "data" / "processed" / "smp2020_weibo_emotion_intent_1200.csv"
OUTPUT_DIR = SCRIPT_DIR / "data" / "deepseek_labeled"
CALIBRATION_PREDS_PATH = OUTPUT_DIR / "calibration_predictions.jsonl"
CALIBRATION_REPORT_PATH = OUTPUT_DIR / "calibration_report.json"
SEED = 42

# 13 labels sorted
ALL_LABELS = sorted(VALID_LABELS)


def stratified_sample(df: pd.DataFrame, intent_col: str, n: int = 200, seed: int = SEED) -> pd.DataFrame:
    """Stratified sampling proportional to class distribution, min 2 per class."""
    dist = df[intent_col].value_counts()
    total = len(df)

    # Proportional allocation with min 2
    allocations = {}
    for label, count in dist.items():
        prop = count / total
        allocations[label] = max(2, round(prop * n))

    # Adjust to hit exactly n
    diff = sum(allocations.values()) - n
    if diff != 0:
        # Sort by proportional ratio (largest ratio first if reducing)
        sorted_labels = sorted(
            allocations.keys(),
            key=lambda l: allocations[l] / max(dist[l] / total, 0.001),
            reverse=(diff > 0)
        )
        for label in sorted_labels:
            if diff == 0:
                break
            if diff > 0 and allocations[label] > 2:
                allocations[label] -= 1
                diff -= 1
            elif diff < 0 and allocations[label] < dist[label]:
                allocations[label] += 1
                diff += 1

    # Sample from each class
    random.seed(seed)
    sampled_indices = []
    for label, k in allocations.items():
        class_indices = df[df[intent_col] == label].index.tolist()
        sampled = random.sample(class_indices, min(k, len(class_indices)))
        sampled_indices.extend(sampled)

    result = df.loc[sampled_indices].copy()
    result = result.sample(frac=1, random_state=seed).reset_index(drop=True)
    return result


async def label_calibration_set(texts: List[str], checkpoint_path: Optional[str] = None) -> List[Dict]:
    """Label all calibration texts using DeepSeek API (single pass, temp=0.1)."""
    # Try to resume from checkpoint
    results = []
    start_index = 0

    if checkpoint_path and Path(str(checkpoint_path)).exists():
        with open(str(checkpoint_path), "r", encoding="utf-8") as f:
            saved = json.load(f)
            results = saved.get("results", [])
            start_index = saved.get("next_index", 0)
        print(f"[RESUME] Loaded {start_index} results from checkpoint")

    if start_index >= len(texts):
        print("[SKIP] All texts already labeled")
        return results

    remaining = texts[start_index:]
    print(f"[LABELING] {len(remaining)} texts remaining (temp=0.1, single pass)")

    for i, text in enumerate(remaining):
        idx = start_index + i
        print(f"  [{idx+1}/{len(texts)}] Labeling...", end=" ", flush=True)
        result = await classify_single(text)
        results.append(result)
        print(f"→ {result['label']} (conf={result['confidence']})")

        # Checkpoint every 20 items
        if (idx + 1) % 20 == 0 and checkpoint_path:
            checkpoint_data = {
                "results": results,
                "next_index": idx + 1
            }
            with open(str(checkpoint_path), "w", encoding="utf-8") as f:
                json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
            print(f"  [CHECKPOINT] Saved {idx + 1} results")

    # Final checkpoint
    if checkpoint_path:
        checkpoint_data = {
            "results": results,
            "next_index": len(texts)
        }
        with open(str(checkpoint_path), "w", encoding="utf-8") as f:
            json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
        print(f"  [CHECKPOINT] Final: {len(results)} results saved")

    return results


def compute_metrics(true_labels: List[str], pred_labels: List[str]) -> Dict:
    """Compute accuracy, F1-macro, per-class metrics, confusion matrix."""
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_recall_fscore_support,
        confusion_matrix, classification_report
    )

    # Overall metrics
    accuracy = accuracy_score(true_labels, pred_labels)
    f1_macro = f1_score(true_labels, pred_labels, average='macro', zero_division=0)

    # Per-class metrics
    per_class = classification_report(
        true_labels, pred_labels, labels=ALL_LABELS, zero_division=0, output_dict=True
    )

    # Clean per-class metrics (only keep our 13 labels)
    per_class_metrics = {}
    for label in ALL_LABELS:
        if label in per_class:
            per_class_metrics[label] = {
                "precision": round(per_class[label]["precision"], 4),
                "recall": round(per_class[label]["recall"], 4),
                "f1-score": round(per_class[label]["f1-score"], 4),
                "support": int(per_class[label]["support"])
            }

    # Confusion matrix (13x13)
    cm = confusion_matrix(true_labels, pred_labels, labels=ALL_LABELS)
    cm_list = cm.tolist()

    # Classification report string
    report_str = classification_report(
        true_labels, pred_labels, labels=ALL_LABELS, zero_division=0
    )

    return {
        "accuracy": round(accuracy, 4),
        "f1_macro": round(f1_macro, 4),
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm_list,
        "confusion_matrix_labels": ALL_LABELS,
        "classification_report_str": report_str,
        "total_samples": len(true_labels)
    }


def find_top_confusions(metrics: Dict, top_n: int = 5) -> List[Dict]:
    """Find the most confused label pairs from confusion matrix."""
    cm = np.array(metrics["confusion_matrix"])
    labels = metrics["confusion_matrix_labels"]

    pairs = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if i != j and cm[i][j] > 0:
                pairs.append({
                    "true_label": labels[i],
                    "pred_label": labels[j],
                    "count": int(cm[i][j])
                })

    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_n]


def analyze_errors(
    true_labels: List[str], pred_labels: List[str],
    texts: List[str], top_n: int = 10
) -> List[Dict]:
    """Collect misclassified examples for analysis."""
    errors = []
    for i, (true_l, pred_l) in enumerate(zip(true_labels, pred_labels)):
        if true_l != pred_l:
            errors.append({
                "index": i,
                "text": texts[i][:100],
                "true_label": true_l,
                "pred_label": pred_l
            })
    return errors[:top_n]


async def run_calibration(
    iteration: int = 1,
    prompt_version_desc: str = "v1: original prompt",
    max_iterations: int = 3
) -> Dict:
    """Run one calibration iteration."""
    print(f"\n{'='*60}")
    print(f"  CALIBRATION ITERATION {iteration}")
    print(f"  Prompt: {prompt_version_desc}")
    print(f"{'='*60}\n")

    # Load baseline
    df = pd.read_csv(BASELINE_PATH)
    intent_col = df.columns[3]
    text_col = df.columns[1]

    # Stratified sample 200
    print("[SAMPLE] Stratified sampling 200 from 1200 baseline...")
    cal_df = stratified_sample(df, intent_col, n=200)
    texts = cal_df[text_col].tolist()
    true_labels = cal_df[intent_col].tolist()
    print(f"  Sampled {len(cal_df)} texts across {cal_df[intent_col].nunique()} classes")

    # Label with DeepSeek
    checkpoint = str(OUTPUT_DIR / f"calibration_checkpoint_v{iteration}.json")
    predictions = await label_calibration_set(texts, checkpoint_path=checkpoint)

    if len(predictions) != len(true_labels):
        print(f"[ERROR] Prediction count {len(predictions)} != true label count {len(true_labels)}")
        return None

    pred_labels = [p["label"] for p in predictions]

    # Save predictions JSONL
    preds_path = str(CALIBRATION_PREDS_PATH) if iteration == 1 else str(
        OUTPUT_DIR / f"calibration_predictions_v{iteration}.jsonl"
    )
    with open(preds_path, "w", encoding="utf-8") as f:
        for i, (text, true_l, pred) in enumerate(zip(texts, true_labels, predictions)):
            record = {
                "index": i,
                "text": text,
                "true_label": true_l,
                "pred_label": pred["label"],
                "confidence": pred["confidence"],
                "reasoning": pred["reasoning"],
                "correct": true_l == pred["label"]
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[SAVE] Predictions saved to {preds_path}")

    # Compute metrics
    metrics = compute_metrics(true_labels, pred_labels)
    top_confusions = find_top_confusions(metrics)
    error_examples = analyze_errors(true_labels, pred_labels, texts)

    # Print results
    print(f"\n[RESULTS] Iteration {iteration}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  F1-macro:  {metrics['f1_macro']:.4f}")
    print(f"\n  Per-class F1:")
    worst_f1 = 1.0
    worst_label = ""
    for label, m in sorted(metrics["per_class_metrics"].items()):
        status = "✓" if m["f1-score"] >= 0.60 else "✗"
        print(f"    {status} {label}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1-score']:.3f} (n={m['support']})")
        if m["f1-score"] < worst_f1:
            worst_f1 = m["f1-score"]
            worst_label = label

    print(f"\n  Worst class: {worst_label} (F1={worst_f1:.3f})")
    print(f"\n  Top-5 confused pairs:")
    for pair in top_confusions:
        print(f"    {pair['count']}: {pair['true_label']} → {pair['pred_label']}")

    print(f"\n{metrics['classification_report_str']}")

    return {
        "iteration": iteration,
        "prompt_version": prompt_version_desc,
        "accuracy": metrics["accuracy"],
        "f1_macro": metrics["f1_macro"],
        "per_class_metrics": metrics["per_class_metrics"],
        "confusion_matrix": metrics["confusion_matrix"],
        "confusion_matrix_labels": metrics["confusion_matrix_labels"],
        "top_confusions": top_confusions,
        "error_examples": error_examples,
        "total_samples": metrics["total_samples"],
        "timestamp": datetime.now(timezone.utc).isoformat()
    }


async def main():
    """Run calibration with up to 3 iterations."""
    print("Task 2: Baseline校准 (金标准验证)")
    print(f"Target: F1-macro >= 0.85")
    print(f"Date: {datetime.now(timezone.utc).isoformat()}\n")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Check for existing calibration report
    report_path = str(CALIBRATION_REPORT_PATH)
    existing_report = None
    if Path(report_path).exists():
        with open(report_path, "r", encoding="utf-8") as f:
            existing_report = json.load(f)
        print(f"[EXISTS] Found existing calibration_report.json")
        print(f"  Previous iterations: {len(existing_report.get('prompt_iterations', []))}")
        print(f"  Last F1-macro: {existing_report.get('f1_macro', 'N/A')}")

    prompt_iterations = []
    if existing_report:
        prompt_iterations = existing_report.get("prompt_iterations", [])

    # Run calibration iterations
    iteration = len(prompt_iterations) + 1

    while iteration <= 3:
        prompt_desc = f"v{iteration}: original prompt" if iteration == 1 else f"v{iteration}: adjusted prompt (TBD)"
        result = await run_calibration(
            iteration=iteration,
            prompt_version_desc=prompt_desc,
            max_iterations=3
        )

        if result is None:
            print("[ERROR] Calibration failed, stopping")
            break

        prompt_iterations.append(result)
        f1 = result["f1_macro"]

        # Check if target met
        if f1 >= 0.85:
            print(f"\n{'='*60}")
            print(f"  ✓ CALIBRATION PASSED: F1-macro = {f1:.4f} >= 0.85")
            print(f"  Iterations used: {iteration}")
            print(f"{'='*60}")
            break
        else:
            print(f"\n{'='*60}")
            print(f"  ✗ CALIBRATION NOT MET: F1-macro = {f1:.4f} < 0.85")
            print(f"  Analyzing errors for prompt improvement...")
            print(f"{'='*60}")

            if iteration >= 3:
                print("[STOP] Maximum 3 iterations reached. USER DECISION REQUIRED.")
                break

            # Analyze what to fix
            top_confusions = result["top_confusions"]
            worst_classes = sorted(
                result["per_class_metrics"].items(),
                key=lambda x: x[1]["f1-score"]
            )[:3]

            print(f"\n  Suggested improvements:")
            for label, m in worst_classes:
                print(f"    - {label}: F1={m['f1-score']:.3f}, needs better examples")
            for pair in top_confusions[:3]:
                print(f"    - Distinguish {pair['true_label']} vs {pair['pred_label']} ({pair['count']} errors)")

            # Update prompt description for next iteration
            iteration += 1
            # The next iteration will use the same base prompt
            # If needed, the prompt can be adjusted in deepseek_label.py

    # Build final report
    final_result = prompt_iterations[-1] if prompt_iterations else None
    if final_result is None:
        print("[FATAL] No calibration results")
        return

    report = {
        "accuracy": final_result["accuracy"],
        "f1_macro": final_result["f1_macro"],
        "per_class_metrics": final_result["per_class_metrics"],
        "confusion_matrix": final_result["confusion_matrix"],
        "confusion_matrix_labels": final_result["confusion_matrix_labels"],
        "total_samples": final_result["total_samples"],
        "target_f1_macro": 0.85,
        "passed": final_result["f1_macro"] >= 0.85,
        "prompt_iterations": prompt_iterations,
        "num_iterations": len(prompt_iterations),
        "top_confusions": final_result["top_confusions"],
        "created_at": datetime.now(timezone.utc).isoformat()
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n[SAVE] Calibration report saved to {report_path}")

    # Copy latest predictions as the main predictions file
    latest_iter = len(prompt_iterations)
    latest_preds = OUTPUT_DIR / f"calibration_predictions_v{latest_iter}.jsonl"
    if latest_preds.exists():
        import shutil
        shutil.copy(str(latest_preds), str(CALIBRATION_PREDS_PATH))
        print(f"[SAVE] Final predictions copied to {CALIBRATION_PREDS_PATH}")

    # Print final summary
    print(f"\n{'='*60}")
    print(f"  FINAL REPORT")
    print(f"{'='*60}")
    print(f"  Accuracy:  {report['accuracy']:.4f}")
    print(f"  F1-macro:  {report['f1_macro']:.4f}")
    print(f"  Passed:    {'YES ✓' if report['passed'] else 'NO ✗'}")
    print(f"  Iterations: {report['num_iterations']}")
    print(f"{'='*60}")


if __name__ == "__main__":
    asyncio.run(main())
