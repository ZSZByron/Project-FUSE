#!/usr/bin/env python3
"""
Merge emotion labels from three sources with priority:
1. smp_clean.csv (highest priority)
2. train_augmented.jsonl (second priority)
3. MISSING marker (fallback)

Output: labeled_with_emotion.jsonl with emotion and emotion_source fields
"""

import json
import csv
from pathlib import Path
from collections import Counter

# Configuration
INPUT_LABELED = Path("FUSE/M1_感知层/data/01_labeled/deepseek/labeled_raw.jsonl")
INPUT_SMP = Path("FUSE/M1_感知层/data/01_labeled/smp_clean.csv")
INPUT_TRAIN = Path("FUSE/M1_感知层/data/01_labeled/train_augmented.jsonl")
OUTPUT = Path("FUSE/M1_感知层/data/01_labeled/deepseek/labeled_with_emotion.jsonl")

# Emotion ID to string mapping (from train_augmented.jsonl)
EMOTION_ID_TO_STR = {
    0: 'angry',
    1: 'fear',
    2: 'happy',
    3: 'neutral',
    4: 'sad',
    5: 'surprise'
}

def load_labeled_raw(path):
    """Load labeled_raw.jsonl records"""
    records = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            records.append(json.loads(line.strip()))
    return records

def build_smp_mapping(path):
    """
    Build text -> emotion mapping from smp_clean.csv
    Uses .strip() for text matching
    Returns: dict{text: emotion_string}
    """
    mapping = {}
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row['text'].strip()
            emotion = row['smp_emotion'].strip()
            if text and emotion:  # Skip empty emotions
                mapping[text] = emotion
    return mapping

def build_train_mapping(path):
    """
    Build text -> emotion mapping from train_augmented.jsonl
    Uses .strip() for text matching
    Returns: dict{text: emotion_string}
    """
    mapping = {}
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            record = json.loads(line.strip())
            text = record['text'].strip()
            emotion_id = record['emotion_id']
            mapping[text] = EMOTION_ID_TO_STR[emotion_id]
    return mapping

def merge_emotions(records, smp_map, train_map):
    """
    Merge emotions with priority: smp > train > MISSING
    Returns: list of records with emotion and emotion_source fields
    """
    result = []
    source_stats = Counter()
    emotion_stats = Counter()

    for record in records:
        text = record['text'].strip()

        # Priority 1: Check smp_clean.csv
        if text in smp_map:
            emotion = smp_map[text]
            source = 'smp'
            source_stats['smp'] += 1
        # Priority 2: Check train_augmented.jsonl
        elif text in train_map:
            emotion = train_map[text]
            source = 'train_augmented'
            source_stats['train_augmented'] += 1
        # Priority 3: MISSING marker
        else:
            emotion = 'MISSING'
            source = 'missing'
            source_stats['missing'] += 1

        # Add emotion fields to record
        record['emotion'] = emotion
        record['emotion_source'] = source
        result.append(record)

        # Track emotion stats (excluding MISSING)
        if emotion != 'MISSING':
            emotion_stats[emotion] += 1

    return result, source_stats, emotion_stats

def print_statistics(source_stats, emotion_stats, total_count):
    """Print merge statistics"""
    print("=" * 60)
    print("EMOTION MERGE STATISTICS")
    print("=" * 60)
    print(f"\nTotal records: {total_count}")
    print("\nSource distribution:")
    for source, count in source_stats.most_common():
        percentage = (count / total_count) * 100
        print(f"  {source:15s}: {count:5d} ({percentage:5.1f}%)")

    print("\nEmotion distribution (excluding MISSING):")
    for emotion, count in emotion_stats.most_common():
        percentage = (count / sum(emotion_stats.values())) * 100 if sum(emotion_stats.values()) > 0 else 0
        print(f"  {emotion:10s}: {count:5d} ({percentage:5.1f}%)")

    print(f"\nMISSING count: {source_stats['missing']} ({(source_stats['missing']/total_count)*100:.1f}%)")
    print("=" * 60)

def main():
    # Load all data sources
    print("Loading data sources...")
    labeled_records = load_labeled_raw(INPUT_LABELED)
    smp_map = build_smp_mapping(INPUT_SMP)
    train_map = build_train_mapping(INPUT_TRAIN)

    print(f"  labeled_raw.jsonl: {len(labeled_records)} records")
    print(f"  smp_clean.csv: {len(smp_map)} text-emotion mappings")
    print(f"  train_augmented.jsonl: {len(train_map)} text-emotion mappings")

    # Merge emotions
    print("\nMerging emotions...")
    merged_records, source_stats, emotion_stats = merge_emotions(labeled_records, smp_map, train_map)

    # Write output
    print(f"Writing output to {OUTPUT}...")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, 'w', encoding='utf-8') as f:
        for record in merged_records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')

    # Print statistics
    print_statistics(source_stats, emotion_stats, len(merged_records))

    # Validate no data loss
    assert len(merged_records) == len(labeled_records), f"Data loss! {len(merged_records)} != {len(labeled_records)}"
    print(f"\n[OK] Validation passed: {len(merged_records)} records in, {len(merged_records)} records out")

if __name__ == "__main__":
    main()
