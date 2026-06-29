#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1: Load and Merge Data (Task 5/6 - Part 1)

Usage:
  cd H:\AI chat\FUSE
  F:\AnaconDA\envs\fuse_env\python.exe scripts\step1_load_merge.py
"""

import json
from pathlib import Path

# Paths
BASE_DIR = Path(r"H:\AI chat\FUSE")
LABELED_PATH = BASE_DIR / "data" / "deepseek_labeled" / "labeled_with_emotion.jsonl"
AUGMENTATION_PATH = BASE_DIR / "data" / "deepseek_labeled" / "augmentation_pool.jsonl"
OUTPUT_PATH = BASE_DIR / "data" / "deepseek_labeled" / "step1_merged.jsonl"

def load_jsonl(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]

print("[Step 1] Loading and Merging Data...")

# Load labeled data
try:
    with open(LABELED_PATH, 'r', encoding='utf-8') as f:
        labeled_data = [json.loads(line) for line in f if line.strip()]
    print(f"  labeled_with_emotion.jsonl: {len(labeled_data)} records")
except FileNotFoundError:
    print(f"  ERROR: labeled_with_emotion.jsonl not found!")
    exit(1)

# Load augmentation data
try:
    with open(AUGMENTATION_PATH, 'r', encoding='utf-8') as f:
        aug_data = [json.loads(line) for line in f if line.strip()]
    print(f"  augmentation_pool.jsonl: {len(aug_data)} records")
except FileNotFoundError:
    print(f"  augmentation_pool.jsonl not found, using 0 records")
    aug_data = []

# Merge
merged = labeled_data + aug_data
print(f"  Merged total: {len(merged)} records")

# Tag augmented records
for record in aug_data:
    record['augmented'] = True

# Save merged data
with open(OUTPUT_PATH, 'w', encoding='utf-8') as f:
    for record in merged:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')

print(f"✅ Saved: {OUTPUT_PATH}")
print(f"  Records: {len(merged)}")
