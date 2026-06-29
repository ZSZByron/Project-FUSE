"""
task6_add_derived_fields.py - Add all 10 derived fields to balanced_v2.jsonl
and generate comprehensive balance_report_v2.json.

This script:
1. Reads balanced_v2.jsonl (output of balance_dataset.py)
2. Adds derived fields: emotion_id, coarse_emotion, intent_id, coarse_intent, state_id, source, emotion_source
3. Filters out records with emotion="MISSING" (safety check, should be 0 with complete data)
4. Writes updated balanced_v2.jsonl with complete 10-field schema
5. Generates comprehensive balance_report_v2.json

Patterns from create_final_dataset.py lines 144-183.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

# =============================================================================
# Paths
# =============================================================================

DATA_DIR = Path("FUSE/M1_感知层/data/01_labeled/deepseek")
CONFIG_DIR = Path("FUSE/configs")

INPUT_BALANCED = DATA_DIR / "balanced_v2.jsonl"
INPUT_LABELED = DATA_DIR / "labeled_with_emotion.jsonl"
LABEL_MAPS = CONFIG_DIR / "label_maps.json"

OUTPUT_BALANCED = DATA_DIR / "balanced_v2.jsonl"
OUTPUT_REPORT = DATA_DIR / "balance_report_v2.json"

# =============================================================================
# Load Data
# =============================================================================

print("Loading data...")
with open(LABEL_MAPS, 'r', encoding='utf-8') as f:
    label_maps = json.load(f)

with open(INPUT_BALANCED, 'r', encoding='utf-8') as f:
    balanced_data = [json.loads(line) for line in f]

# Also load the full labeled_with_emotion for "before" stats
with open(INPUT_LABELED, 'r', encoding='utf-8') as f:
    labeled_data = [json.loads(line) for line in f]

# Load audit files for stats
deletion_audit = []
aug_audit = []
deletion_path = DATA_DIR / "deletion_audit_v2.jsonl"
aug_path = DATA_DIR / "augmentation_audit_v2.jsonl"
if deletion_path.exists():
    with open(deletion_path, 'r', encoding='utf-8') as f:
        deletion_audit = [json.loads(line) for line in f]
if aug_path.exists():
    with open(aug_path, 'r', encoding='utf-8') as f:
        aug_audit = [json.loads(line) for line in f]

print(f"Balanced records: {len(balanced_data)}")
print(f"Labeled records: {len(labeled_data)}")
print(f"Deletion audit: {len(deletion_audit)}")
print(f"Augmentation audit: {len(aug_audit)}")

# =============================================================================
# Mappings (O(1) lookups)
# =============================================================================

emotion2id = label_maps['emotion2id']
fine2coarse_emotion = label_maps['fine2coarse_emotion']
fine2coarse_intent = label_maps['fine2coarse_intent']
coarse_intent2id = label_maps['coarse_intent2id']
state_matrix = label_maps['state_matrix']

# All 13 fine intents for matrix
ALL_FINE_INTENTS = sorted(fine2coarse_intent.keys())
ALL_EMOTIONS = sorted(emotion2id.keys())

# =============================================================================
# Before Balancing Stats (from full labeled_with_emotion, excluding MISSING)
# =============================================================================

labeled_valid = [r for r in labeled_data if r.get('emotion', 'MISSING') != 'MISSING']
print(f"Valid labeled records (non-MISSING emotion): {len(labeled_valid)}")

before_intent_dist = Counter(r['fine_intent'] for r in labeled_valid)
before_emotion_dist = Counter(r['emotion'] for r in labeled_valid)
before_max_intent = max(before_intent_dist.values())
before_min_intent = min(before_intent_dist.values())
before_max_emotion = max(before_emotion_dist.values())
before_min_emotion = min(before_emotion_dist.values())

# Before joint matrix (fine_intent x emotion)
before_joint = defaultdict(int)
for r in labeled_valid:
    before_joint[(r['fine_intent'], r['emotion'])] += 1

# =============================================================================
# Filter MISSING emotions from balanced data
# =============================================================================

missing_count = sum(1 for r in balanced_data if r.get('emotion', 'MISSING') == 'MISSING')
print(f"\nRecords with MISSING emotion: {missing_count} (should be 0 with complete labeled data)")
if missing_count == 0:
    print(f"  [OK] All records have valid emotions - no filtering needed")

valid_balanced = [r for r in balanced_data if r.get('emotion', 'MISSING') != 'MISSING']
print(f"Valid balanced records: {len(valid_balanced)}")

# =============================================================================
# Add Derived Fields
# =============================================================================

print("\n=== ADDING DERIVED FIELDS ===")

required_fields = ['text', 'emotion', 'emotion_id', 'coarse_emotion',
                   'fine_intent', 'intent_id', 'coarse_intent', 'state_id', 'source', 'emotion_source']

final_data = []
errors = []

for i, item in enumerate(valid_balanced):
    emotion = item['emotion']
    fine_intent = item['fine_intent']

    # emotion_id
    emotion_id = emotion2id.get(emotion, -1)
    if emotion_id == -1:
        errors.append(f"Record {i}: unknown emotion '{emotion}'")

    # coarse_emotion
    coarse_emotion = fine2coarse_emotion.get(emotion, '未知')
    if coarse_emotion == '未知':
        errors.append(f"Record {i}: no coarse mapping for emotion '{emotion}'")

    # coarse_intent
    coarse_intent = fine2coarse_intent.get(fine_intent, '未知')
    if coarse_intent == '未知':
        errors.append(f"Record {i}: no coarse intent mapping for '{fine_intent}'")

    # intent_id (use coarse_intent2id, -1 for '其它')
    if coarse_intent == '其它':
        intent_id = -1
    else:
        intent_id = coarse_intent2id.get(coarse_intent, -1)

    # state_id
    state_key = f"{coarse_intent},{coarse_emotion}"
    state_id = state_matrix.get(state_key, -1)
    if state_id == -1:
        errors.append(f"Record {i}: no state_matrix entry for '{state_key}'")

    # source: from emotion_source field
    source = item.get('emotion_source', 'unknown')

    record = {
        "text": item['text'],
        "emotion": emotion,
        "emotion_id": emotion_id,
        "coarse_emotion": coarse_emotion,
        "fine_intent": fine_intent,
        "intent_id": intent_id,
        "coarse_intent": coarse_intent,
        "state_id": state_id,
        "source": source,
        "emotion_source": item.get('emotion_source', source),
    }
    final_data.append(record)

if errors:
    print(f"ERRORS during field derivation:")
    for e in errors[:10]:
        print(f"  {e}")
    if len(errors) > 10:
        print(f"  ... and {len(errors)-10} more")
else:
    print(f"No errors. All {len(final_data)} records have valid derived fields.")

# =============================================================================
# After Balancing Stats
# =============================================================================

after_intent_dist = Counter(r['fine_intent'] for r in final_data)
after_emotion_dist = Counter(r['emotion'] for r in final_data)
after_max_intent = max(after_intent_dist.values())
after_min_intent = min(after_intent_dist.values())
after_max_emotion = max(after_emotion_dist.values())
after_min_emotion = min(after_emotion_dist.values())

# After joint matrix
after_joint = defaultdict(int)
for r in final_data:
    after_joint[(r['fine_intent'], r['emotion'])] += 1

print(f"\n=== AFTER BALANCING STATS ===")
print(f"Total: {len(final_data)}")
print(f"Intent max/min: {after_max_intent}/{after_min_intent} = {after_max_intent/after_min_intent:.2f}")
print(f"Emotion max/min: {after_max_emotion}/{after_min_emotion} = {after_max_emotion/after_min_emotion:.2f}")

# =============================================================================
# Write balanced_v2.jsonl (overwrite with derived fields)
# =============================================================================

print("\n=== WRITING balanced_v2.jsonl ===")
with open(OUTPUT_BALANCED, 'w', encoding='utf-8') as f:
    for record in final_data:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
print(f"Written {len(final_data)} records to {OUTPUT_BALANCED}")

# =============================================================================
# Generate Comprehensive balance_report_v2.json
# =============================================================================

print("\n=== GENERATING balance_report_v2.json ===")

# Build joint matrix as dicts (13 intents x 6 emotions)
def build_joint_dict(joint_counter):
    matrix = {}
    for fi in ALL_FINE_INTENTS:
        row = {}
        for em in ALL_EMOTIONS:
            row[em] = joint_counter.get((fi, em), 0)
        matrix[fi] = row
    return matrix

# Deletion stats by intent and emotion
del_intent_dist = Counter(r.get('fine_intent', 'unknown') for r in deletion_audit)
del_emotion_dist = Counter(r.get('emotion', 'unknown') for r in deletion_audit)

# Augmentation stats by intent and emotion
aug_intent_dist = Counter(r.get('fine_intent', 'unknown') for r in aug_audit)
aug_emotion_dist = Counter(r.get('emotion', 'unknown') for r in aug_audit)

# Class weights
total_samples = len(final_data)
num_intents = 13
class_weights = {}
for intent, count in sorted(after_intent_dist.items()):
    weight = round(total_samples / (num_intents * count), 4)
    class_weights[intent] = weight

report = {
    "metadata": {
        "total_input": len(labeled_data),
        "augmentation_pool_size": len(aug_audit),
        "merged_total": len(labeled_data) + len(aug_audit),
        "total_balanced": len(final_data),
        "total_deleted": len(deletion_audit),
        "total_augmented": len(aug_audit),
        "total_missing_emotion_removed": missing_count,
        "num_fine_intents": 13,
        "num_emotions": 6,
        "num_states": 15,
        "balancing_strategy": "4-phase marginal-independent: augment + intent_prune + emotion_prune + min_class_protect",
        "parameters": {
            "target_per_intent": 250,
            "target_per_emotion": 400,
            "min_intent_size": 100,
            "min_emotion_size": 200
        }
    },
    "before_balancing": {
        "fine_intent_distribution": dict(before_intent_dist),
        "emotion_distribution": dict(before_emotion_dist),
        "fine_intent_max_min_ratio": round(before_max_intent / before_min_intent, 2),
        "emotion_max_min_ratio": round(before_max_emotion / before_min_emotion, 2),
        "total_valid_samples": len(labeled_valid)
    },
    "after_balancing": {
        "fine_intent_distribution": dict(after_intent_dist),
        "emotion_distribution": dict(after_emotion_dist),
        "fine_intent_max_min_ratio": round(after_max_intent / after_min_intent, 2),
        "emotion_max_min_ratio": round(after_max_emotion / after_min_emotion, 2),
        "total_samples": len(final_data)
    },
    "joint_matrix": {
        "before": build_joint_dict(before_joint),
        "after": build_joint_dict(after_joint)
    },
    "augmentation_stats": {
        "total": len(aug_audit),
        "by_intent": dict(aug_intent_dist),
        "by_emotion": dict(aug_emotion_dist),
        "sources": {"deepseek": len(aug_audit)}
    },
    "deletion_stats": {
        "total": len(deletion_audit),
        "by_intent": dict(del_intent_dist),
        "by_emotion": dict(del_emotion_dist)
    },
    "deletion_breakdown": {
        "intent_prune_count": sum(1 for r in deletion_audit if r.get('reason', '') == 'intent_prune'),
        "emotion_prune_count": sum(1 for r in deletion_audit if r.get('reason', '') == 'emotion_prune'),
        "total": len(deletion_audit)
    },
    "class_weights": class_weights,
    "balance_equation": {
        "formula": "balanced = labeled_input + augmented - deleted",
        "calculation": f"{len(final_data)} = {len(labeled_data)} + {len(aug_audit)} - {len(deletion_audit)}",
        "verified": len(final_data) == len(labeled_data) + len(aug_audit) - len(deletion_audit)
    },
    "state_id_distribution": dict(Counter(r['state_id'] for r in final_data)),
    "schema": {
        "fields": required_fields,
        "field_types": {
            "text": "string",
            "emotion": "string (one of: angry, fear, happy, neutral, sad, surprise)",
            "emotion_id": "int (0-5)",
            "coarse_emotion": "string (one of: 正面, 中性, 负面)",
            "fine_intent": "string (one of 13 fine intents)",
            "intent_id": "int (0-3, or -1 for 其它)",
            "coarse_intent": "string (one of: 投诉, 咨询, 建议, 表扬, 其它)",
            "state_id": "int (0-14)",
            "source": "string (smp, train_augmented, smp_aug, deepseek)",
            "emotion_source": "string (smp, train_augmented, smp_aug, deepseek)"
        }
    }
}

with open(OUTPUT_REPORT, 'w', encoding='utf-8') as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"Written {OUTPUT_REPORT}")

# =============================================================================
# Schema Verification
# =============================================================================

print("\n=== SCHEMA VERIFICATION ===")
sample = final_data[0]
actual_fields = set(sample.keys())
missing_fields = set(required_fields) - actual_fields
if missing_fields:
    print(f"ERROR: Missing fields: {missing_fields}")
else:
    print(f"All {len(required_fields)} required fields present: OK")

# Verify state_id
state_errors = []
for r in final_data:
    key = f"{r['coarse_intent']},{r['coarse_emotion']}"
    expected = state_matrix.get(key, -1)
    if r['state_id'] != expected:
        state_errors.append((r['text'][:30], key, r['state_id'], expected))

print(f"state_id errors: {len(state_errors)}")

# Verify emotion_id
emotion_id_errors = sum(1 for r in final_data if r['emotion_id'] != emotion2id.get(r['emotion'], -1))
print(f"emotion_id errors: {emotion_id_errors}")

print("\n=== DONE ===")
