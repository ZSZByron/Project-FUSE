#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fallback augmentation pool builder using rule-based matching.
Uses keyword heuristics when DeepSeek API is unavailable.
"""

import json
import csv
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List
import random


# ==================== CONFIG ====================
SCARACITY_THRESHOLD = 250
TARGET_SUPPLEMENT = 200

# Intent-emotion correlation for sampling
INTENT_EMOTION_MAP = {
    '资讯-求证': ['neutral', 'surprise'],
    '资讯-推测': ['happy', 'neutral'],
    '观点-批评': ['angry', 'sad'],
    '观点-指责': ['angry', 'fear'],
}

VALID_EMOTIONS = {'angry', 'fear', 'happy', 'neutral', 'sad', 'surprise'}

# Rule-based keyword patterns for intent matching
INTENT_PATTERNS = {
    '资讯-求证': [
        r'真的吗', r'真的假的', r'是不是', r'对吗', r'确认', r'核实',
        r'准确吗', r'可靠吗', r'消息来源', r'谁说', r'真的',
        r'疑问', r'求证', r'真假', r'传言', r'辟谣'
    ],
    '资讯-推测': [
        r'可能', r'应该', r'估计', r'大概', r'预计', r'推测',
        r'预测', r'觉得', r'感觉', r'应该会', r'可能会',
        r'估计是', r'看.*像', r'趋势', r'未来'
    ],
    '观点-批评': [
        r'太.*了', r'不好', r'问题', r'不行', r'差', r'烂',
        r'失败', r'不足', r'缺陷', r'需要改进', r'有待',
        r'不够', r'缺乏', r'失望'
    ],
    '观点-指责': [
        r'你们', r'他们', r'必须', r'应该', r'负责', r'给说法',
        r'太过分', r'不负责任', r'害', r'责任', r'义务',
        r'必须要', r'为什么.*不', r'怎么能'
    ],
}


# ==================== FUNCTIONS ====================

def load_jsonl(path: str) -> List[Dict]:
    """Load JSONL file."""
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def save_jsonl(data: List[Dict], path: str):
    """Save to JSONL file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def analyze_intent_distribution(data: List[Dict]) -> Counter:
    """Analyze fine_intent distribution."""
    return Counter(record['fine_intent'] for record in data)


def identify_scarcity_classes(intent_counts: Counter) -> Dict[str, Dict]:
    """Identify scarcity classes below threshold."""
    scarcity = {}
    for intent, count in intent_counts.items():
        if count < SCARACITY_THRESHOLD:
            deficit = TARGET_SUPPLEMENT - count
            max_allowed = int(TARGET_SUPPLEMENT * 1.2)
            scarcity[intent] = {
                'current': count,
                'target': TARGET_SUPPLEMENT,
                'deficit': deficit,
                'max_allowed': max_allowed
            }
    return scarcity


def load_smp_clean(path: str) -> List[Dict]:
    """Load smp_clean.csv."""
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)


def build_used_text_set(labeled_path: str) -> set:
    """Build set of texts already used."""
    labeled = load_jsonl(labeled_path)
    return set(record['text'].strip() for record in labeled)


def filter_available_smp(smp_data: List[Dict], used_texts: set) -> List[Dict]:
    """Filter SMP data to exclude used texts."""
    available = []
    for row in smp_data:
        text = row.get('text', '').strip()
        if text and text not in used_texts:
            available.append(row)
    return available


def group_by_emotion(smp_data: List[Dict]) -> Dict[str, List[Dict]]:
    """Group SMP records by emotion."""
    emotion_pools = defaultdict(list)
    for row in smp_data:
        emotion = row.get('smp_emotion', '').strip().lower()
        if emotion in VALID_EMOTIONS:
            emotion_pools[emotion].append(row)
    return emotion_pools


def match_intent_by_keywords(text: str, target_intent: str) -> float:
    """Calculate keyword match score for target intent."""
    if target_intent not in INTENT_PATTERNS:
        return 0.5  # Neutral score for classes without patterns

    patterns = INTENT_PATTERNS[target_intent]
    match_count = 0
    text_lower = text.lower()

    for pattern in patterns:
        if re.search(pattern, text_lower):
            match_count += 1

    # Score based on pattern matches
    if match_count == 0:
        return 0.3  # Low confidence for no matches
    elif match_count == 1:
        return 0.6  # Medium confidence for 1 match
    else:
        return 0.8  # High confidence for 2+ matches


def sample_and_match_candidates(
    intent_class: str,
    emotion_pools: Dict[str, List[Dict]],
    scarcity_info: Dict,
    intent_emotion_map: Dict[str, List[str]]
) -> List[Dict]:
    """Sample candidates and filter by keyword matching."""
    target_emotions = intent_emotion_map.get(intent_class, list(VALID_EMOTIONS))
    max_count = scarcity_info['max_allowed']

    # Sample from correlated emotions
    candidates = []
    for emotion in target_emotions:
        if len(candidates) >= max_count * 2:  # Sample 2x to filter
            break
        pool = emotion_pools.get(emotion, [])
        random.shuffle(pool)
        needed = max_count * 2 - len(candidates)
        candidates.extend(pool[:needed])

    # Filter by keyword matching
    matched = []
    for candidate in candidates[:max_count * 3]:  # Check up to 3x
        text = candidate['text']
        score = match_intent_by_keywords(text, intent_class)

        if score >= 0.5:  # Medium or high confidence
            matched.append({
                'text': text,
                'emotion': candidate.get('smp_emotion', ''),
                'fine_intent': intent_class,
                'confidence': score,
                'emotion_source': 'smp_aug',
                'intent_source': 'rule_based'
            })

        if len(matched) >= max_count:
            break

    # Sort by confidence and return top max_count
    matched.sort(key=lambda x: x['confidence'], reverse=True)
    return matched[:max_count]


def build_augmentation_pool_rule_based(
    scarcity_classes: Dict[str, Dict],
    emotion_pools: Dict[str, List[Dict]]
) -> List[Dict]:
    """Build augmentation pool using rule-based matching."""
    augmentation_pool = []

    for intent_class, scarcity_info in scarcity_classes.items():
        print(f"\n{'='*60}")
        print(f"Processing {intent_class}")
        print(f"  Current: {scarcity_info['current']}, Target: {scarcity_info['target']}")
        print(f"{'='*60}")

        matched = sample_and_match_candidates(
            intent_class,
            emotion_pools,
            scarcity_info,
            INTENT_EMOTION_MAP
        )

        print(f"[OK] Matched {len(matched)} candidates using rule-based filtering")
        augmentation_pool.extend(matched)

    return augmentation_pool


def verify_augmentation_pool(
    augmentation_pool: List[Dict],
    original_data: List[Dict],
    output_path: str
):
    """Verify augmentation pool."""
    print(f"\n{'='*60}")
    print("VERIFICATION")
    print(f"{'='*60}")

    required_fields = {'text', 'emotion', 'fine_intent', 'confidence', 'emotion_source', 'intent_source'}
    malformed = [r for r in augmentation_pool if not required_fields.issubset(r.keys())]
    print(f"[INFO] Total records: {len(augmentation_pool)}")
    print(f"[INFO] Malformed: {len(malformed)}")

    assert all(r.get('emotion_source') == 'smp_aug' for r in augmentation_pool)
    print("[OK] All records have emotion_source='smp_aug'")

    assert all(r.get('intent_source') == 'rule_based' for r in augmentation_pool)
    print("[OK] All records have intent_source='rule_based'")

    original_texts = set(r['text'].strip() for r in original_data)
    dup_count = sum(1 for r in augmentation_pool if r['text'].strip() in original_texts)
    print(f"[INFO] Duplicates with original: {dup_count}")
    assert dup_count == 0

    intent_counts = Counter(r['fine_intent'] for r in augmentation_pool)
    print(f"\n[INFO] Intent distribution:")
    for intent, count in sorted(intent_counts.items()):
        print(f"  {intent}: {count}")

    emotion_counts = Counter(r['emotion'] for r in augmentation_pool)
    print(f"\n[INFO] Emotion distribution:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")

    avg_confidence = sum(r['confidence'] for r in augmentation_pool) / len(augmentation_pool)
    print(f"\n[INFO] Average confidence: {avg_confidence:.2f}")

    verification = {
        'total_records': len(augmentation_pool),
        'malformed': len(malformed),
        'duplicates': dup_count,
        'intent_distribution': dict(intent_counts),
        'emotion_distribution': dict(emotion_counts),
        'avg_confidence': avg_confidence,
        'status': 'PASSED'
    }

    verification_path = output_path.replace('.jsonl', '_verification.json')
    with open(verification_path, 'w', encoding='utf-8') as f:
        json.dump(verification, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Verification saved to {verification_path}")


def main():
    """Main execution."""
    print("="*60)
    print("AUGMENTATION POOL BUILDER (Rule-Based Fallback)")
    print("="*60)

    base_dir = Path('FUSE')
    labeled_path = base_dir / 'data/deepseek_labeled/labeled_with_emotion.jsonl'
    smp_path = base_dir / 'data/processed/smp_clean.csv'
    output_path = base_dir / 'data/deepseek_labeled/augmentation_pool.jsonl'

    print("\n[1/5] Analyzing intent distribution...")
    labeled_data = load_jsonl(str(labeled_path))
    intent_counts = analyze_intent_distribution(labeled_data)

    print("\n[2/5] Identifying scarcity classes...")
    scarcity_classes = identify_scarcity_classes(intent_counts)

    print(f"\n[OK] Found {len(scarcity_classes)} scarcity classes")

    print("\n[3/5] Loading and filtering SMP data...")
    smp_data = load_smp_clean(str(smp_path))
    used_texts = build_used_text_set(str(labeled_path))
    available_smp = filter_available_smp(smp_data, used_texts)
    emotion_pools = group_by_emotion(available_smp)

    print(f"[OK] Available for augmentation: {len(available_smp)} records")

    print("\n[4/5] Building augmentation pool (rule-based)...")
    augmentation_pool = build_augmentation_pool_rule_based(
        scarcity_classes,
        emotion_pools
    )

    print("\n[5/5] Saving and verifying...")
    save_jsonl(augmentation_pool, str(output_path))
    print(f"[OK] Saved {len(augmentation_pool)} records to {output_path}")

    verify_augmentation_pool(augmentation_pool, labeled_data, str(output_path))

    print(f"\n{'='*60}")
    print("AUGMENTATION POOL BUILD COMPLETE")
    print(f"{'='*60}")
    print(f"\n[INFO] Method: Rule-based keyword matching")
    print(f"[INFO] Total records: {len(augmentation_pool)}")
    print(f"[INFO] Output: {output_path}")


if __name__ == '__main__':
    main()
