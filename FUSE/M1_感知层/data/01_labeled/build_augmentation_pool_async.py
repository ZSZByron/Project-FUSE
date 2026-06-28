#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build augmentation pool for scarcity intent classes from SMP remaining data.

Refactored to use proven async pattern from deepseek_label.py
"""

import json
import csv
import os
import asyncio
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Any
from openai import AsyncOpenAI
from dotenv import load_dotenv
import random

load_dotenv()

# ==================== CONFIG ====================
SCARACITY_THRESHOLD = 250  # Classes below this need augmentation
TARGET_SUPPLEMENT = 200    # Target to supplement each scarcity class to
MAX_OVERSUPPLEMENT = 1.2   # Max 120% of target (avoid over-supplementation)

# Intent-emotion correlation for sampling strategy
INTENT_EMOTION_MAP = {
    '资讯-求证': ['neutral', 'surprise'],      # Verification often neutral/surprised
    '资讯-推测': ['happy', 'neutral'],         # Speculation often positive/neutral
    '观点-批评': ['angry', 'sad'],             # Criticism often negative
    '观点-指责': ['angry', 'fear'],            # Blame often angry/fearful
}

VALID_EMOTIONS = {'angry', 'fear', 'happy', 'neutral', 'sad', 'surprise'}

# 13 intent classes
INTENT_CLASSES = [
    '资讯-分享', '资讯-推测', '资讯-求证', '资讯-提问',
    '观点-赞扬', '观点-批评', '观点-指责', '观点-抱怨',
    '建议-建议', '建议-呼吁',
    '表达-抒发', '表达-吐槽', '表达-调侃',
]

# API Configuration (reuse pattern from deepseek_label.py)
API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = "deepseek-chat"
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

# Few-shot examples for intent classification
INTENT_FEW_SHOT = [
    {
        "text": "真的吗？这个消息来源可靠吗？",
        "intent": "资讯-求证"
    },
    {
        "text": "我觉得下周可能会出台新政策",
        "intent": "资讯-推测"
    },
    {
        "text": "这样做太不负责任了",
        "intent": "观点-批评"
    },
    {
        "text": "都是你们害的！",
        "intent": "观点-指责"
    },
]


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
            max_allowed = int(TARGET_SUPPLEMENT * MAX_OVERSUPPLEMENT)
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
    """Build set of texts already used in labeled_raw."""
    labeled = load_jsonl(labeled_path)
    return set(record['text'].strip() for record in labeled)


def filter_available_smp(smp_data: List[Dict], used_texts: set) -> List[Dict]:
    """Filter SMP data to exclude already used texts."""
    available = []
    for row in smp_data:
        text = row.get('text', '').strip()
        if text and text not in used_texts:
            available.append(row)
    return available


def group_by_emotion(smp_data: List[Dict]) -> Dict[str, List[Dict]]:
    """Group SMP records by smp_emotion."""
    emotion_pools = defaultdict(list)
    for row in smp_data:
        emotion = row.get('smp_emotion', '').strip().lower()
        if emotion in VALID_EMOTIONS:
            emotion_pools[emotion].append(row)
    return emotion_pools


def sample_candidates_for_intent(
    intent_class: str,
    emotion_pools: Dict[str, List[Dict]],
    scarcity_info: Dict,
    intent_emotion_map: Dict[str, List[str]]
) -> List[Dict]:
    """Sample candidates from emotion pools for a specific intent class."""
    target_emotions = intent_emotion_map.get(intent_class, list(VALID_EMOTIONS))
    deficit = scarcity_info['deficit']
    max_allowed = scarcity_info['max_allowed']

    candidates = []

    # Sample from correlated emotions first
    for emotion in target_emotions:
        if len(candidates) >= max_allowed:
            break
        pool = emotion_pools.get(emotion, [])
        random.shuffle(pool)  # In-place shuffle for randomness
        needed = max_allowed - len(candidates)
        candidates.extend(pool[:needed])

    return candidates[:max_allowed]


def build_system_prompt() -> str:
    """Build system prompt for intent classification."""
    few_shot_str = '\n'.join([
        f"文本: {ex['text']}\n意图: {ex['intent']}\n"
        for ex in INTENT_FEW_SHOT
    ])

    intent_list_str = '\n'.join([f"{i+1}. {cls}" for i, cls in enumerate(INTENT_CLASSES)])

    prompt = f"""你是专业的文本意图分类助手。请分析给定的文本，将其归类到以下13个意图类别之一：

{intent_list_str}

参考示例：
{few_shot_str}

请分析文本并输出JSON格式，包含以下字段：
- "predicted_intent": 预测的意图类别（必须从上述13类中选择）
- "confidence": 置信度（1-10的整数，10为最确定）
- "reasoning": 判断理由（简短说明）

只输出JSON，不要输出其他内容。"""

    return prompt


async def classify_single_async(
    client: AsyncOpenAI,
    text: str,
    temperature: float = 0.1
) -> Dict:
    """
    Classify single text with intent annotation using async API.

    Args:
        client: AsyncOpenAI client
        text: Text to classify
        temperature: Sampling temperature

    Returns:
        Dict with keys: predicted_intent, confidence, reasoning
    """
    if not API_KEY:
        print("[WARNING] DEEPSEEK_API_KEY not set, returning fallback")
        return {
            'predicted_intent': '资讯-分享',
            'confidence': 5,
            'reasoning': 'API Key not set, using fallback',
            'success': False,
            'fallback': True
        }

    system_prompt = build_system_prompt()
    truncated = text[:500]  # Limit text length

    for attempt in range(MAX_RETRIES):
        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": truncated}
                    ],
                    temperature=temperature,
                    max_tokens=200,
                    response_format={"type": "json_object"}
                ),
                timeout=REQUEST_TIMEOUT
            )

            content = response.choices[0].message.content
            if content is None:
                raise ValueError("API returned empty content")

            result = json.loads(content)
            predicted = result.get("predicted_intent", "")

            # Validate label
            if predicted in INTENT_CLASSES:
                confidence = result.get("confidence", 5)
                reasoning = result.get("reasoning", "")
                return {
                    'predicted_intent': predicted,
                    'confidence': min(10, max(1, confidence)),
                    'reasoning': reasoning,
                    'success': True
                }

            # Invalid label, retry with enhanced prompt
            if attempt == 0:
                retry_prompt = system_prompt + f"\n\n## 严格提醒\n你必须从以下有效标签中选择:\n" + ", ".join(sorted(INTENT_CLASSES)) + "\n只输出JSON，不要输出其他内容。"

                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=MODEL,
                        messages=[
                            {"role": "system", "content": retry_prompt},
                            {"role": "user", "content": truncated}
                        ],
                        temperature=temperature,
                        max_tokens=200,
                        response_format={"type": "json_object"}
                    ),
                    timeout=REQUEST_TIMEOUT
                )

                content = response.choices[0].message.content
                if content is not None:
                    retry_result = json.loads(content)
                    retry_label = retry_result.get("predicted_intent", "")
                    if retry_label in INTENT_CLASSES:
                        confidence = retry_result.get("confidence", 5)
                        reasoning = retry_result.get("reasoning", "")
                        return {
                            'predicted_intent': retry_label,
                            'confidence': min(10, max(1, confidence)),
                            'reasoning': reasoning,
                            'success': True
                        }

            # Still invalid, wait and retry
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** (attempt + 1))

        except asyncio.TimeoutError:
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** (attempt + 1))
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** (attempt + 1))

    # All retries failed
    return {
        'predicted_intent': '资讯-分享',
        'confidence': 1,
        'reasoning': f'API failed after {MAX_RETRIES} retries',
        'success': False,
        'error': 'Max retries exceeded'
    }


async def batch_classify_async(
    candidates: List[Dict],
    checkpoint_path: str,
    semaphore_value: int = 5
) -> List[Dict]:
    """
    Batch classify candidates with async API, with checkpoint support.

    Args:
        candidates: List of candidate records with 'text' field
        checkpoint_path: Path to save/load checkpoint
        semaphore_value: Max concurrent API calls

    Returns:
        List of annotated records
    """
    # Load checkpoint if exists
    annotated = []
    text_to_result = {}

    if os.path.exists(checkpoint_path):
        checkpoint_data = load_jsonl(checkpoint_path)
        for item in checkpoint_data:
            text_to_result[item['text']] = item
        annotated = checkpoint_data.copy()
        print(f"[OK] Loaded {len(checkpoint_data)} from checkpoint")

    # Filter out already annotated
    to_annotate = [c for c in candidates if c['text'] not in text_to_result]

    if not to_annotate:
        print("[OK] All candidates already annotated")
        return annotated

    print(f"[INFO] Annotating {len(to_annotate)} candidates with DeepSeek...")

    # Initialize client
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

    # Process with semaphore
    semaphore = asyncio.Semaphore(semaphore_value)

    async def process_with_limit(item: Dict):
        async with semaphore:
            result = await classify_single_async(client, item['text'])

            # Add metadata
            annotation = {
                'text': item['text'],
                'predicted_intent': result['predicted_intent'],
                'confidence': result['confidence'] / 10.0,  # Convert to 0-1 scale
                'reasoning': result['reasoning'],
                'smp_emotion': item.get('smp_emotion', ''),
                'annotated': result.get('success', False)
            }

            # Safe text for display
            safe_text = item['text'][:15].encode('ascii', 'ignore').decode('ascii', 'ignore')
            if result.get('success'):
                print(f"[OK] {safe_text}... -> {result['predicted_intent']}")
            else:
                print(f"[FAIL] {safe_text}... - {result.get('error', 'Unknown')}")

            return annotation

    # Process in batches
    batch_size = 50
    for i in range(0, len(to_annotate), batch_size):
        batch = to_annotate[i:i+batch_size]
        print(f"[INFO] Processing batch {i//batch_size + 1}/{(len(to_annotate)-1)//batch_size + 1}")

        tasks = [process_with_limit(item) for item in batch]
        batch_results = await asyncio.gather(*tasks, return_exceptions=True)

        for result in batch_results:
            if isinstance(result, Exception):
                print(f"[ERROR] Exception in batch: {str(result)}")
                continue
            if isinstance(result, dict):
                annotated.append(result)
                text_to_result[result['text']] = result

        # Save checkpoint after each batch
        save_jsonl(annotated, checkpoint_path)
        print(f"[INFO] Checkpoint saved: {len(annotated)} total")

    return annotated


def filter_by_target_intent(
    annotated: List[Dict],
    target_intent: str,
    max_count: int
) -> List[Dict]:
    """Filter annotations where predicted intent matches target."""
    matched = [a for a in annotated if a.get('predicted_intent') == target_intent]
    # Sort by confidence, take top max_count
    matched.sort(key=lambda x: x.get('confidence', 0), reverse=True)
    return matched[:max_count]


async def build_augmentation_pool_async(
    scarcity_classes: Dict[str, Dict],
    emotion_pools: Dict[str, List[Dict]],
    checkpoint_dir: str,
    output_path: str
) -> List[Dict]:
    """Build augmentation pool for all scarcity classes using async API."""
    augmentation_pool = []

    for intent_class, scarcity_info in scarcity_classes.items():
        print(f"\n{'='*60}")
        print(f"Processing {intent_class}")
        print(f"  Current: {scarcity_info['current']}, Target: {scarcity_info['target']}, Max: {scarcity_info['max_allowed']}")
        print(f"{'='*60}")

        # Sample candidates
        candidates = sample_candidates_for_intent(
            intent_class,
            emotion_pools,
            scarcity_info,
            INTENT_EMOTION_MAP
        )

        print(f"[INFO] Sampled {len(candidates)} candidates")

        # Annotate with DeepSeek (async)
        checkpoint_path = os.path.join(checkpoint_dir, f'intent_{intent_class.replace("-", "_")}.jsonl')
        annotated = await batch_classify_async(candidates, checkpoint_path, semaphore_value=5)

        # Filter by target intent
        max_count = scarcity_info['max_allowed']
        matched = filter_by_target_intent(annotated, intent_class, max_count)

        print(f"[OK] Matched {len(matched)} candidates for {intent_class}")

        # Convert to augmentation format
        for item in matched:
            aug_record = {
                'text': item['text'],
                'emotion': item.get('smp_emotion', ''),
                'fine_intent': item['predicted_intent'],
                'confidence': item.get('confidence', 0.8),
                'emotion_source': 'smp_aug',
                'intent_source': 'deepseek'
            }
            augmentation_pool.append(aug_record)

    return augmentation_pool


def verify_augmentation_pool(
    augmentation_pool: List[Dict],
    original_data: List[Dict],
    output_path: str
):
    """Verify augmentation pool correctness."""
    print(f"\n{'='*60}")
    print("VERIFICATION")
    print(f"{'='*60}")

    # Check format
    required_fields = {'text', 'emotion', 'fine_intent', 'confidence', 'emotion_source', 'intent_source'}
    malformed = [r for r in augmentation_pool if not required_fields.issubset(r.keys())]
    print(f"[INFO] Total records: {len(augmentation_pool)}")
    print(f"[INFO] Malformed records: {len(malformed)}")
    assert len(malformed) == 0, "Malformed records found!"

    # Check emotion_source
    assert all(r.get('emotion_source') == 'smp_aug' for r in augmentation_pool), \
        "All records should have emotion_source='smp_aug'"
    print("[OK] All records have emotion_source='smp_aug'")

    # Check intent_source
    assert all(r.get('intent_source') == 'deepseek' for r in augmentation_pool), \
        "All records should have intent_source='deepseek'"
    print("[OK] All records have intent_source='deepseek'")

    # Check no duplicates with original
    original_texts = set(r['text'].strip() for r in original_data)
    aug_texts = [r for r in augmentation_pool if r['text'].strip() in original_texts]
    print(f"[INFO] Duplicates with original: {len(aug_texts)}")
    assert len(aug_texts) == 0, "Duplicates found with original data!"
    print("[OK] No duplicates with original data")

    # Intent distribution
    intent_counts = Counter(r['fine_intent'] for r in augmentation_pool)
    print(f"\n[INFO] Intent distribution in augmentation pool:")
    for intent, count in sorted(intent_counts.items()):
        print(f"  {intent}: {count}")

    # Emotion distribution
    emotion_counts = Counter(r['emotion'] for r in augmentation_pool)
    print(f"\n[INFO] Emotion distribution in augmentation pool:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")

    # Save verification output
    verification = {
        'total_records': len(augmentation_pool),
        'malformed': len(malformed),
        'duplicates': len(aug_texts),
        'intent_distribution': dict(intent_counts),
        'emotion_distribution': dict(emotion_counts),
        'status': 'PASSED' if len(malformed) == 0 and len(aug_texts) == 0 else 'FAILED'
    }

    verification_path = output_path.replace('.jsonl', '_verification.json')
    with open(verification_path, 'w', encoding='utf-8') as f:
        json.dump(verification, f, ensure_ascii=False, indent=2)

    print(f"\n[OK] Verification saved to {verification_path}")
    print(f"[OK] Status: {verification['status']}")


async def main_async():
    """Main async execution."""
    print("="*60)
    print("INTENT SCARCITY CLASS AUGMENTATION POOL BUILDER")
    print("="*60)

    # Check API key
    if not API_KEY:
        print("[WARNING] DEEPSEEK_API_KEY not set in environment")
        print("[INFO] Set with: set DEEPSEEK_API_KEY=your_key (Windows)")
        print("[INFO] Or export DEEPSEEK_API_KEY=your_key (Linux/Mac)")
        print("[ABORT] Cannot proceed without API key")
        return

    print(f"[OK] API key configured: {API_KEY[:10]}...{API_KEY[-4:]}")

    # Paths
    base_dir = Path(r'H:\AI chat\FUSE')
    labeled_path = base_dir / 'data/deepseek_labeled/labeled_with_emotion.jsonl'
    smp_path = base_dir / 'data/processed/smp_clean.csv'
    output_path = base_dir / 'data/deepseek_labeled/augmentation_pool.jsonl'
    checkpoint_dir = base_dir / 'data/deepseek_labeled/intent_checkpoint'

    os.makedirs(checkpoint_dir, exist_ok=True)

    # Step 1: Analyze intent distribution
    print("\n[1/7] Analyzing intent distribution...")
    labeled_data = load_jsonl(str(labeled_path))
    intent_counts = analyze_intent_distribution(labeled_data)

    print("\n[INFO] Current intent distribution (sorted):")
    for intent, count in sorted(intent_counts.items(), key=lambda x: x[1]):
        print(f"  {intent}: {count}")

    # Step 2: Identify scarcity classes
    print(f"\n[2/7] Identifying scarcity classes (< {SCARACITY_THRESHOLD})...")
    scarcity_classes = identify_scarcity_classes(intent_counts)

    if not scarcity_classes:
        print("[OK] No scarcity classes found! All classes >= threshold.")
        return

    print(f"\n[OK] Found {len(scarcity_classes)} scarcity classes:")
    for intent, info in sorted(scarcity_classes.items(), key=lambda x: x[1]['current']):
        print(f"  {intent}:")
        print(f"    Current: {info['current']}")
        print(f"    Target: {info['target']}")
        print(f"    Deficit: {info['deficit']}")
        print(f"    Max allowed: {info['max_allowed']}")

    # Step 3: Load SMP clean data
    print(f"\n[3/7] Loading smp_clean.csv...")
    smp_data = load_smp_clean(str(smp_path))
    print(f"[OK] Loaded {len(smp_data)} records from smp_clean.csv")

    # Step 4: Build used text set and filter available
    print(f"\n[4/7] Filtering available SMP records...")
    used_texts = build_used_text_set(str(labeled_path))
    print(f"[INFO] Found {len(used_texts)} texts already in labeled data")

    available_smp = filter_available_smp(smp_data, used_texts)
    print(f"[OK] Available for augmentation: {len(available_smp)} records")

    # Step 5: Group by emotion
    print(f"\n[5/7] Grouping available SMP by emotion...")
    emotion_pools = group_by_emotion(available_smp)
    print("\n[INFO] Emotion pool sizes:")
    for emotion in sorted(VALID_EMOTIONS):
        count = len(emotion_pools.get(emotion, []))
        print(f"  {emotion}: {count}")

    # Step 6: Build augmentation pool (async)
    print(f"\n[6/7] Building augmentation pool with async API...")
    augmentation_pool = await build_augmentation_pool_async(
        scarcity_classes,
        emotion_pools,
        str(checkpoint_dir),
        str(output_path)
    )

    # Step 7: Save and verify
    print(f"\n[7/7] Saving and verifying augmentation pool...")
    save_jsonl(augmentation_pool, str(output_path))
    print(f"[OK] Saved {len(augmentation_pool)} records to {output_path}")

    verify_augmentation_pool(augmentation_pool, labeled_data, str(output_path))

    print(f"\n{'='*60}")
    print("AUGMENTATION POOL BUILD COMPLETE")
    print(f"{'='*60}")
    print(f"\n[OK] Output: {output_path}")
    print(f"[OK] Total augmentation records: {len(augmentation_pool)}")


def main():
    """Main entry point."""
    asyncio.run(main_async())


if __name__ == '__main__':
    main()
