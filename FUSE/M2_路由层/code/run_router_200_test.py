#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run router on 200-sample test and analyze route distribution
"""

import json
import sys
from pathlib import Path
from collections import Counter

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from router import Router


def run_router_on_test_data():
    """Run router on test_new_200.jsonl and analyze distribution"""

    test_file = Path("data/processed/test_new_200.jsonl")

    if not test_file.exists():
        print(f"[ERROR] Test file not found: {test_file}")
        return

    print(f"Loading test data from {test_file}...")

    # Initialize router
    print("Initializing router...")
    router = Router()
    print("[OK] Router initialized")

    # Read test data
    test_samples = []
    with open(test_file, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            test_samples.append(data)

    print(f"[OK] Loaded {len(test_samples)} test samples")
    print()

    # Run router on each sample
    print("Running router on test samples...")
    print("=" * 60)

    route_counts = Counter()
    results = []

    for i, sample in enumerate(test_samples, 1):
        text = sample.get('text', '')

        if not text:
            continue

        try:
            result = router.route(text)
            route = result.get('route', 'unknown')
            rule_id = result.get('rule_id', -1)

            route_counts[route] += 1

            results.append({
                'text': text[:50] + '...' if len(text) > 50 else text,
                'route': route,
                'rule_id': rule_id,
                'top_emotion': max(result.get('prob_dict', {}).get('emotion', {}).items(), key=lambda x: x[1])[0] if result.get('prob_dict', {}).get('emotion') else 'unknown',
                'top_intent': max(result.get('prob_dict', {}).get('intent', {}).items(), key=lambda x: x[1])[0] if result.get('prob_dict', {}).get('intent') else 'unknown',
            })

            if i % 50 == 0:
                print(f"Processed {i}/{len(test_samples)} samples...")

        except Exception as e:
            print(f"[ERROR] Failed to process sample {i}: {e}")
            continue

    print()
    print("=" * 60)
    print("ROUTE DISTRIBUTION RESULTS")
    print("=" * 60)

    total = sum(route_counts.values())
    print(f"Total samples processed: {total}")
    print()
    print("Route distribution:")
    for route, count in sorted(route_counts.items()):
        percentage = (count / total) * 100 if total > 0 else 0
        print(f"  {route:20s}: {count:4d} ({percentage:5.2f}%)")

    print()
    print("Verification routes:")
    verify_sarcasm = route_counts.get('verify_sarcasm', 0)
    verify_biz = route_counts.get('verify_biz', 0)
    total_verify = verify_sarcasm + verify_biz

    print(f"  verify_sarcasm: {verify_sarcasm}")
    print(f"  verify_biz: {verify_biz}")
    print(f"  Total verify routes: {total_verify}")

    if total_verify >= 3:
        print()
        print("[PASS] Route diversity improved (verify routes >= 3)")
    else:
        print()
        print("[FAIL] Route diversity not improved (verify routes < 3)")

    # Save results
    output_file = Path("predict/results/router_200_sample_results.jsonl")
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    print()
    print(f"[OK] Results saved to {output_file}")

    # Save route distribution summary
    summary_file = Path("predict/results/route_distribution_summary.json")
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump({
            'total_samples': total,
            'route_counts': dict(route_counts),
            'verify_sarcasm_count': verify_sarcasm,
            'verify_biz_count': verify_biz,
            'total_verify_routes': total_verify,
            'improved': total_verify >= 3
        }, f, ensure_ascii=False, indent=2)

    print(f"[OK] Summary saved to {summary_file}")


if __name__ == "__main__":
    print("Router 200-Sample Test Analysis")
    print("=" * 60)
    print()

    run_router_on_test_data()
