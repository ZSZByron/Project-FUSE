#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
新旧对比验证脚本 + 全链路冒烟测试

功能:
1. 加载 best_model_fixed2_backup (旧) 和 best_model_fixed2 (新) 模型
2. 在 test.jsonl 上评估两个模型，输出对比表
3. 在 test_new_200.jsonl 上运行路由器，输出路由分布对比
4. 综合判定: PASS (提升) 或 CEILING (无提升但可接受)
5. 全链路冒烟测试: MTLPredictor -> StateMatcher -> Mock -> Router -> call_llm
"""

import os
from dotenv import load_dotenv
load_dotenv()
import sys
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter
from tqdm import tqdm

# 必须在导入transformers之前设置镜像
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

from src.model import MTLBertModel
from src.dataset import MTLDataset, collate_fn
from src.state_matcher import StateMatcher
from transformers import BertTokenizer
from torch.utils.data import DataLoader

# ============================================================
# Configuration
# ============================================================

OLD_CHECKPOINT = str(project_root / "checkpoints" / "best_model_fixed2_backup")
NEW_CHECKPOINT = str(project_root / "checkpoints" / "best_model_fixed2")
LABEL_MAPS_PATH = str(project_root / "configs" / "label_maps.json")
TEST_JSONL = str(project_root / "data" / "processed" / "test.jsonl")
TEST_NEW_200_JSONL = str(project_root / "data" / "processed" / "test_new_200.jsonl")
RESULTS_DIR = str(project_root / "predict" / "results" / "comparison")

# Expected baselines (from Task 1)
EXPECTED_OLD_EMO_ACC = 0.708
EXPECTED_OLD_INT_ACC = 0.531
IMPROVEMENT_THRESHOLD = 0.005  # 0.5% minimum improvement to be meaningful


# ============================================================
# Model Evaluation
# ============================================================

def load_model_and_tokenizer(checkpoint_path: str, device: str) -> Tuple:
    """Load model and tokenizer from checkpoint."""
    print(f"  Loading model from: {checkpoint_path}")
    model = MTLBertModel.from_pretrained(checkpoint_path)
    tokenizer = BertTokenizer.from_pretrained(checkpoint_path)
    model = model.to(device)
    model.eval()
    return model, tokenizer


def evaluate_model(
    model,
    tokenizer,
    test_jsonl: str,
    device: str,
    batch_size: int = 32
) -> Dict:
    """
    Evaluate a single model on test data.

    Returns:
        {
            "emo_acc": float,
            "int_acc": float,
            "total_samples": int,
            "emo_correct": int,
            "int_correct": int,
            "per_emotion_acc": dict,
            "per_intent_acc": dict,
        }
    """
    # Load label maps
    with open(LABEL_MAPS_PATH, 'r', encoding='utf-8') as f:
        label_maps = json.load(f)
    id2emotion = {v: k for k, v in label_maps['emotion2id'].items()}
    id2intent = {v: k for k, v in label_maps['intent2id'].items()}

    # Load dataset
    dataset = MTLDataset(test_jsonl)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer)
    )

    total = 0
    emo_correct = 0
    int_correct = 0

    # Per-class tracking
    emo_total = Counter()
    emo_correct_per = Counter()
    int_total = Counter()
    int_correct_per = Counter()

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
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
                    continue  # skip masked samples for emotion
                if i_label == -100:
                    continue  # skip masked samples for intent

                total += 1

                # Emotion accuracy
                if emo_preds[i] == e_label:
                    emo_correct += 1
                    emo_correct_per[id2emotion[e_label]] += 1
                emo_total[id2emotion[e_label]] += 1

                # Intent accuracy
                if int_preds[i] == i_label:
                    int_correct += 1
                    int_correct_per[id2intent[i_label]] += 1
                int_total[id2intent[i_label]] += 1

    emo_acc = emo_correct / max(total, 1)
    int_acc = int_correct / max(total, 1)

    # Per-class accuracy
    per_emotion_acc = {}
    for emo in sorted(id2emotion.values()):
        if emo_total[emo] > 0:
            per_emotion_acc[emo] = emo_correct_per[emo] / emo_total[emo]
        else:
            per_emotion_acc[emo] = 0.0

    per_intent_acc = {}
    for intent in sorted(id2intent.values()):
        if int_total[intent] > 0:
            per_intent_acc[intent] = int_correct_per[intent] / int_total[intent]
        else:
            per_intent_acc[intent] = 0.0

    return {
        "emo_acc": emo_acc,
        "int_acc": int_acc,
        "total_samples": total,
        "emo_correct": emo_correct,
        "int_correct": int_correct,
        "per_emotion_acc": per_emotion_acc,
        "per_intent_acc": per_intent_acc,
    }


# ============================================================
# Router Comparison
# ============================================================

def run_router_on_data(
    checkpoint_path: str,
    data_jsonl: str,
    label_maps_path: str = LABEL_MAPS_PATH,
    device: str = None,
    max_samples: int = 0,  # 0 = all
) -> Dict:
    """
    Run the Router pipeline on data and collect route distribution.

    Uses MTL model to predict, then StateMatcher for routing.
    Does NOT call LLM (mock that part).

    Returns:
        {
            "route_counts": Counter,
            "total_processed": int,
            "results": list of dicts,
        }
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(checkpoint_path, device)

    # Load label maps
    with open(label_maps_path, 'r', encoding='utf-8') as f:
        label_maps = json.load(f)
    id2emotion = {v: k for k, v in label_maps['emotion2id'].items()}
    id2intent = {v: k for k, v in label_maps['intent2id'].items()}

    # Initialize StateMatcher
    state_matcher = StateMatcher(label_maps_path)

    # Load data
    samples = []
    with open(data_jsonl, 'r', encoding='utf-8') as f:
        for line in f:
            samples.append(json.loads(line.strip()))

    if max_samples > 0:
        samples = samples[:max_samples]

    route_counts = Counter()
    results = []

    with torch.no_grad():
        for sample in tqdm(samples, desc="Routing"):
            text = sample.get('text', '')
            if not text:
                continue

            # Tokenize
            encoded = tokenizer(
                text, padding=True, truncation=True,
                max_length=128, return_tensors="pt"
            )
            input_ids = encoded['input_ids'].to(device)
            attention_mask = encoded['attention_mask'].to(device)

            # MTL predict
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            emotion_logits = outputs['emotion_logits'][0]
            intent_logits = outputs['intent_logits'][0]

            emotion_probs = torch.softmax(emotion_logits, dim=-1).cpu().numpy()
            intent_probs = torch.softmax(intent_logits, dim=-1).cpu().numpy()

            prob_dict = {
                "emotion": {id2emotion[i]: float(p) for i, p in enumerate(emotion_probs)},
                "intent": {id2intent[i]: float(p) for i, p in enumerate(intent_probs)},
            }

            # StateMatcher routing
            route = state_matcher.first_layer_match(prob_dict)
            route_counts[route] += 1

            top_emo = max(prob_dict["emotion"].items(), key=lambda x: x[1])
            top_int = max(prob_dict["intent"].items(), key=lambda x: x[1])

            results.append({
                "text": text[:50] + "..." if len(text) > 50 else text,
                "route": route,
                "top_emotion": top_emo[0],
                "top_emo_prob": round(top_emo[1], 4),
                "top_intent": top_int[0],
                "top_int_prob": round(top_int[1], 4),
            })

    # Free model memory
    del model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return {
        "route_counts": route_counts,
        "total_processed": sum(route_counts.values()),
        "results": results,
    }


# ============================================================
# Full Pipeline Smoke Test
# ============================================================

def full_pipeline_smoke_test(
    checkpoint_path: str = NEW_CHECKPOINT,
    label_maps_path: str = LABEL_MAPS_PATH,
) -> Dict:
    """
    Full pipeline smoke test:
    MTLPredictor -> StateMatcher -> Mock classifiers -> Router -> call_llm

    Uses mock LLM client to avoid external API calls.
    Tests 3 representative inputs covering different routes.
    """
    from router import Router
    from llm_client import LLMClient

    print("\n" + "=" * 70)
    print("FULL PIPELINE SMOKE TEST")
    print("=" * 70)

    test_cases = [
        {
            "name": "Clear business complaint (angry + 观点-抱怨)",
            "text": "你们公司这个产品太烂了，根本用不了！",
            "expected_route_in": ["direct", "verify_biz"],
        },
        {
            "name": "Sarcasm candidate (mixed signals)",
            "text": "哇，你们这服务真是棒极了，让我等了3个小时！",
            "expected_route_in": ["verify_sarcasm", "direct", "verify_biz"],
        },
        {
            "name": "Self-domain expression (happy + 表达-抒发)",
            "text": "今天天气真好，出去走走心情不错，感觉生活真美好",
            "expected_route_in": ["silent", "direct"],
        },
    ]

    # Create a mock LLM client that returns deterministic responses
    class MockLLMClient(LLMClient):
        def _mock_call(self, prompt, system_prompt=None):
            return "[Mock LLM Response] 法则已处理，响应已生成。"

    # Initialize Router with mock LLM
    router = Router(
        checkpoint_path=checkpoint_path,
        label_maps_path=label_maps_path,
        llm_client=MockLLMClient(timeout=5),
        mock_mode=True,
    )

    results = []
    all_passed = True

    for i, tc in enumerate(test_cases, 1):
        print(f"\n--- Test Case {i}: {tc['name']} ---")
        print(f"Text: {tc['text']}")

        try:
            result = router.route(tc['text'])

            route = result.get('route', 'unknown')
            rule_id = result.get('rule_id', -1)
            llm_response = result.get('llm_response', '')

            top_emo = max(result['prob_dict']['emotion'].items(), key=lambda x: x[1])
            top_int = max(result['prob_dict']['intent'].items(), key=lambda x: x[1])

            print(f"  Route: {route}")
            print(f"  Rule ID: {rule_id}")
            print(f"  Top Emotion: {top_emo[0]} ({top_emo[1]:.4f})")
            print(f"  Top Intent: {top_int[0]} ({top_int[1]:.4f})")
            print(f"  LLM Response: {llm_response[:80]}...")

            # Validate: route must be valid, rule_id must be in range, llm_response must exist
            valid_routes = {"direct", "verify_biz", "verify_sarcasm", "silent"}
            route_ok = route in valid_routes
            rule_ok = 0 <= rule_id <= 14
            llm_ok = len(llm_response) > 0

            passed = route_ok and rule_ok and llm_ok

            # Check if route is in expected set
            if tc.get("expected_route_in"):
                route_expected = route in tc["expected_route_in"]
                if not route_expected:
                    print(f"  [WARN] Route '{route}' not in expected: {tc['expected_route_in']}")
                    # Don't fail on route expectation - model predictions vary

            status = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False

            print(f"  Status: {status}")

            results.append({
                "test_case": i,
                "name": tc['name'],
                "text": tc['text'],
                "route": route,
                "rule_id": rule_id,
                "top_emotion": top_emo[0],
                "top_intent": top_int[0],
                "llm_response_prefix": llm_response[:80],
                "passed": passed,
            })

        except Exception as e:
            print(f"  [FAIL] Exception: {e}")
            all_passed = False
            results.append({
                "test_case": i,
                "name": tc['name'],
                "text": tc['text'],
                "error": str(e),
                "passed": False,
            })

    return {
        "all_passed": all_passed,
        "results": results,
    }


# ============================================================
# Comparison & Judgment
# ============================================================

def make_judgment(old_metrics: Dict, new_metrics: Dict) -> Dict:
    """
    Comprehensive judgment: PASS (improvement) or CEILING (no improvement but acceptable).

    Criteria:
    - emo_acc improved >= IMPROVEMENT_THRESHOLD: PASS
    - int_acc improved >= IMPROVEMENT_THRESHOLD: PASS
    - Either improved and other not degraded: PASS
    - No meaningful change but within tolerance: CEILING
    - Degraded: FAIL
    """
    old_emo = old_metrics['emo_acc']
    old_int = old_metrics['int_acc']
    new_emo = new_metrics['emo_acc']
    new_int = new_metrics['int_acc']

    emo_delta = new_emo - old_emo
    int_delta = new_int - old_int

    emo_improved = emo_delta >= IMPROVEMENT_THRESHOLD
    int_improved = int_delta >= IMPROVEMENT_THRESHOLD
    emo_degraded = emo_delta <= -IMPROVEMENT_THRESHOLD
    int_degraded = int_delta <= -IMPROVEMENT_THRESHOLD

    # Determine judgment
    if emo_improved and int_improved:
        judgment = "PASS"
        reason = f"Both metrics improved: emo+{emo_delta:.4f}, int+{int_delta:.4f}"
    elif emo_improved and not int_degraded:
        judgment = "PASS"
        reason = f"Emotion improved+{emo_delta:.4f}, intent stable (delta={int_delta:.4f})"
    elif int_improved and not emo_degraded:
        judgment = "PASS"
        reason = f"Intent improved+{int_delta:.4f}, emotion stable (delta={emo_delta:.4f})"
    elif emo_degraded or int_degraded:
        judgment = "FAIL"
        reason = f"Metrics degraded: emo{emo_delta:+.4f}, int{int_delta:+.4f}"
    else:
        judgment = "CEILING"
        reason = f"No meaningful change: emo{emo_delta:+.4f}, int{int_delta:+.4f}. Model at performance ceiling."

    return {
        "judgment": judgment,
        "reason": reason,
        "old_emo_acc": old_emo,
        "old_int_acc": old_int,
        "new_emo_acc": new_emo,
        "new_int_acc": new_int,
        "emo_delta": emo_delta,
        "int_delta": int_delta,
        "emo_improved": emo_improved,
        "int_improved": int_improved,
    }


def print_comparison_table(old_metrics: Dict, new_metrics: Dict, judgment: Dict):
    """Print formatted comparison table."""
    print("\n" + "=" * 70)
    print("MODEL COMPARISON: OLD vs NEW")
    print("=" * 70)
    print()
    print(f"{'Metric':<25} {'Old (backup)':>14} {'New (fixed2)':>14} {'Delta':>10} {'Status':>8}")
    print("-" * 70)

    emo_delta = new_metrics['emo_acc'] - old_metrics['emo_acc']
    int_delta = new_metrics['int_acc'] - old_metrics['int_acc']

    emo_status = "UP" if emo_delta >= IMPROVEMENT_THRESHOLD else ("DOWN" if emo_delta <= -IMPROVEMENT_THRESHOLD else "--")
    int_status = "UP" if int_delta >= IMPROVEMENT_THRESHOLD else ("DOWN" if int_delta <= -IMPROVEMENT_THRESHOLD else "--")

    print(f"{'Emotion Accuracy':<25} {old_metrics['emo_acc']:>13.4f} {new_metrics['emo_acc']:>14.4f} {emo_delta:>+10.4f} {emo_status:>8}")
    print(f"{'Intent Accuracy':<25} {old_metrics['int_acc']:>13.4f} {new_metrics['int_acc']:>14.4f} {int_delta:>+10.4f} {int_status:>8}")
    print(f"{'Total Samples':<25} {old_metrics['total_samples']:>14d} {new_metrics['total_samples']:>14d} {'':>10} {'':>8}")
    print()
    print(f"Expected old baseline: emo ~{EXPECTED_OLD_EMO_ACC:.3f}, int ~{EXPECTED_OLD_INT_ACC:.3f}")
    print()

    # Per-emotion comparison
    print("Per-Emotion Accuracy:")
    print(f"  {'Emotion':<12} {'Old':>10} {'New':>10} {'Delta':>8}")
    print(f"  {'-'*40}")
    for emo in sorted(old_metrics['per_emotion_acc'].keys()):
        o = old_metrics['per_emotion_acc'].get(emo, 0)
        n = new_metrics['per_emotion_acc'].get(emo, 0)
        d = n - o
        print(f"  {emo:<12} {o:>9.4f} {n:>10.4f} {d:>+8.4f}")

    # Per-intent comparison (top 5 deltas)
    print("\nPer-Intent Accuracy (top deltas):")
    all_intents = sorted(set(old_metrics['per_intent_acc'].keys()) | set(new_metrics['per_intent_acc'].keys()))
    intent_deltas = []
    for intent in all_intents:
        o = old_metrics['per_intent_acc'].get(intent, 0)
        n = new_metrics['per_intent_acc'].get(intent, 0)
        intent_deltas.append((intent, o, n, n - o))
    intent_deltas.sort(key=lambda x: abs(x[3]), reverse=True)

    print(f"  {'Intent':<16} {'Old':>8} {'New':>8} {'Delta':>8}")
    print(f"  {'-'*40}")
    for intent, o, n, d in intent_deltas[:7]:
        print(f"  {intent:<16} {o:>7.4f} {n:>8.4f} {d:>+8.4f}")

    print()
    print("=" * 70)
    print(f"JUDGMENT: {judgment['judgment']}")
    print(f"  {judgment['reason']}")
    print("=" * 70)


def print_router_comparison(old_router: Dict, new_router: Dict):
    """Print router distribution comparison."""
    print("\n" + "=" * 70)
    print("ROUTER DISTRIBUTION COMPARISON")
    print("=" * 70)
    print()

    all_routes = sorted(set(old_router['route_counts'].keys()) | set(new_router['route_counts'].keys()))

    print(f"{'Route':<20} {'Old (backup)':>14} {'New (fixed2)':>14} {'Delta':>8}")
    print("-" * 60)

    for route in all_routes:
        old_c = old_router['route_counts'].get(route, 0)
        new_c = new_router['route_counts'].get(route, 0)
        delta = new_c - old_c
        old_pct = old_c / max(old_router['total_processed'], 1) * 100
        new_pct = new_c / max(new_router['total_processed'], 1) * 100
        print(f"  {route:<18} {old_c:>4d} ({old_pct:>5.1f}%) {new_c:>4d} ({new_pct:>5.1f}%) {delta:>+8d}")

    print()
    old_total = old_router['total_processed']
    new_total = new_router['total_processed']
    print(f"Total processed: Old={old_total}, New={new_total}")

    old_verify = old_router['route_counts'].get('verify_sarcasm', 0) + old_router['route_counts'].get('verify_biz', 0)
    new_verify = new_router['route_counts'].get('verify_sarcasm', 0) + new_router['route_counts'].get('verify_biz', 0)
    print(f"Verify routes:   Old={old_verify}, New={new_verify}")

    print("=" * 70)


# ============================================================
# Main
# ============================================================

def main():
    """Main entry point."""
    sys.stdout.reconfigure(encoding='utf-8')

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print()

    # Create results directory
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ---- Part 1: Model Evaluation Comparison ----
    print("=" * 70)
    print("PART 1: MODEL EVALUATION COMPARISON")
    print("=" * 70)

    # Verify checkpoints exist
    if not Path(OLD_CHECKPOINT).exists():
        print(f"[ERROR] Old checkpoint not found: {OLD_CHECKPOINT}")
        print("  Skipping model comparison (old model missing).")
        old_metrics = None
    else:
        print(f"\n--- Evaluating OLD model: {OLD_CHECKPOINT} ---")
        old_model, old_tokenizer = load_model_and_tokenizer(OLD_CHECKPOINT, device)
        old_metrics = evaluate_model(old_model, old_tokenizer, TEST_JSONL, device)
        print(f"  OLD model: emo_acc={old_metrics['emo_acc']:.4f}, int_acc={old_metrics['int_acc']:.4f}")
        del old_model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    if not Path(NEW_CHECKPOINT).exists():
        print(f"[ERROR] New checkpoint not found: {NEW_CHECKPOINT}")
        print("  Cannot proceed without new model.")
        return

    print(f"\n--- Evaluating NEW model: {NEW_CHECKPOINT} ---")
    new_model, new_tokenizer = load_model_and_tokenizer(NEW_CHECKPOINT, device)
    new_metrics = evaluate_model(new_model, new_tokenizer, TEST_JSONL, device)
    print(f"  NEW model: emo_acc={new_metrics['emo_acc']:.4f}, int_acc={new_metrics['int_acc']:.4f}")
    del new_model
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # If old metrics missing, skip comparison
    if old_metrics is None:
        print("\n[WARN] Old model metrics unavailable. Skipping comparison table.")
        judgment = {"judgment": "UNKNOWN", "reason": "Old model not available for comparison"}
    else:
        judgment = make_judgment(old_metrics, new_metrics)
        print_comparison_table(old_metrics, new_metrics, judgment)

    # ---- Part 2: Router Distribution Comparison ----
    print("\n" + "=" * 70)
    print("PART 2: ROUTER DISTRIBUTION COMPARISON")
    print("=" * 70)

    if Path(TEST_NEW_200_JSONL).exists():
        if old_metrics is not None and Path(OLD_CHECKPOINT).exists():
            print(f"\n--- Routing with OLD model on test_new_200.jsonl ---")
            old_router = run_router_on_data(OLD_CHECKPOINT, TEST_NEW_200_JSONL, device=device)
        else:
            old_router = {"route_counts": Counter(), "total_processed": 0}

        print(f"\n--- Routing with NEW model on test_new_200.jsonl ---")
        new_router = run_router_on_data(NEW_CHECKPOINT, TEST_NEW_200_JSONL, device=device)
        print_router_comparison(old_router, new_router)
    else:
        print(f"[WARN] test_new_200.jsonl not found: {TEST_NEW_200_JSONL}")
        old_router = {"route_counts": Counter(), "total_processed": 0}
        new_router = {"route_counts": Counter(), "total_processed": 0}

    # ---- Part 3: Full Pipeline Smoke Test ----
    if Path(NEW_CHECKPOINT).exists():
        smoke_result = full_pipeline_smoke_test(NEW_CHECKPOINT, LABEL_MAPS_PATH)
        print("\n" + "=" * 70)
        print("SMOKE TEST RESULT")
        print("=" * 70)
        smoke_status = "ALL PASSED" if smoke_result["all_passed"] else "SOME FAILED"
        print(f"  Pipeline smoke test: {smoke_status}")
        for r in smoke_result["results"]:
            status_icon = "PASS" if r.get("passed") else "FAIL"
            print(f"    [{status_icon}] Test {r['test_case']}: {r['name']}")
            if not r.get("passed") and "error" in r:
                print(f"           Error: {r['error']}")
        print("=" * 70)
    else:
        smoke_result = {"all_passed": False}
        print("[WARN] Skipping smoke test - new checkpoint not found.")

    # ---- Save Results ----
    results = {
        "judgment": judgment,
        "old_metrics": old_metrics,
        "new_metrics": new_metrics,
        "old_router_counts": dict(old_router.get("route_counts", {})),
        "new_router_counts": dict(new_router.get("route_counts", {})),
        "old_router_total": old_router.get("total_processed", 0),
        "new_router_total": new_router.get("total_processed", 0),
        "smoke_test_passed": smoke_result.get("all_passed", False),
        "smoke_test_details": smoke_result.get("results", []),
    }

    results_file = Path(RESULTS_DIR) / "comparison_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n[OK] Results saved to {results_file}")

    # ---- Final Summary ----
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(f"  Model Judgment: {judgment.get('judgment', 'UNKNOWN')}")
    print(f"  Reason: {judgment.get('reason', 'N/A')}")
    print(f"  Router Comparison: {new_router.get('total_processed', 0)} samples processed")
    print(f"  Pipeline Smoke Test: {'PASSED' if smoke_result.get('all_passed') else 'FAILED'}")
    print()
    if judgment.get('judgment') == 'PASS':
        print("  >>> OVERALL: PASS - New model shows improvement <<<")
    elif judgment.get('judgment') == 'CEILING':
        print("  >>> OVERALL: CEILING - No meaningful change, model at performance limit <<<")
    elif judgment.get('judgment') == 'FAIL':
        print("  >>> OVERALL: FAIL - New model shows degradation <<<")
    else:
        print("  >>> OVERALL: UNKNOWN - Cannot determine <<<")
    print("=" * 70)


if __name__ == "__main__":
    main()
