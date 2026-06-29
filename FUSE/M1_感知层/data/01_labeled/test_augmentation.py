#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Test augmentation pool script with small sample.
"""

import asyncio
import sys
from pathlib import Path

# Add FUSE to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.build_augmentation_pool_async import (
    load_jsonl,
    analyze_intent_distribution,
    identify_scarcity_classes,
    load_smp_clean,
    build_used_text_set,
    filter_available_smp,
    group_by_emotion,
    INTENT_EMOTION_MAP,
    VALID_EMOTIONS,
    sample_candidates_for_intent
)


async def main():
    """Test with small sample."""
    print("="*60)
    print("AUGMENTATION POOL TEST (Small Sample)")
    print("="*60)

    # Paths
    base_dir = Path('FUSE')
    labeled_path = base_dir / 'data/deepseek_labeled/labeled_with_emotion.jsonl'
    smp_path = base_dir / 'data/processed/smp_clean.csv'

    # Load data
    print("\n[TEST] Loading data...")
    labeled_data = load_jsonl(str(labeled_path))
    smp_data = load_smp_clean(str(smp_path))

    print(f"[OK] Loaded {len(labeled_data)} labeled records")
    print(f"[OK] Loaded {len(smp_data)} SMP records")

    # Analyze scarcity
    intent_counts = analyze_intent_distribution(labeled_data)
    scarcity_classes = identify_scarcity_classes(intent_counts)

    print(f"\n[OK] Found {len(scarcity_classes)} scarcity classes")

    # Test one class
    test_intent = '资讯-求证'
    if test_intent not in scarcity_classes:
        print(f"[ERROR] {test_intent} not in scarcity classes")
        return

    print(f"\n[TEST] Testing {test_intent}")
    scarcity_info = scarcity_classes[test_intent]
    print(f"  Current: {scarcity_info['current']}")
    print(f"  Target: {scarcity_info['target']}")

    # Filter available SMP
    used_texts = build_used_text_set(str(labeled_path))
    available_smp = filter_available_smp(smp_data, used_texts)
    emotion_pools = group_by_emotion(available_smp)

    print(f"\n[OK] Available SMP: {len(available_smp)}")

    # Sample 10 candidates only
    print(f"\n[TEST] Sampling 10 candidates for {test_intent}...")
    test_scarcity = {
        'current': scarcity_info['current'],
        'target': scarcity_info['target'],
        'deficit': 10,
        'max_allowed': 10
    }

    candidates = sample_candidates_for_intent(
        test_intent,
        emotion_pools,
        test_scarcity,
        INTENT_EMOTION_MAP
    )

    print(f"[OK] Sampled {len(candidates)} candidates")
    print(f"\n[TEST] Sample candidates:")
    for i, c in enumerate(candidates[:5], 1):
        safe_text = c['text'][:30].encode('ascii', 'ignore').decode('ascii', 'ignore')
        print(f"  {i}. {safe_text}... [emotion: {c.get('smp_emotion', 'N/A')}]")

    print(f"\n[OK] TEST COMPLETE")
    print(f"[INFO] Script structure working correctly")
    print(f"[INFO] Ready for full execution with API key")


if __name__ == '__main__':
    asyncio.run(main())
