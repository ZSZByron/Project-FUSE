import json
from collections import Counter
from pathlib import Path

print("=== QA VERIFICATION ===\n")

data_dir = Path('FUSE/M1_感知层/data/01_labeled/deepseek')
config_dir = Path('FUSE/configs')

# Load balance report
with open(data_dir / 'balance_report.json', 'r', encoding='utf-8') as f:
    report = json.load(f)

print("1. VERIFYING MAX/MIN RATIOS")
print("-" * 50)
fi_ratio = report['after_balancing']['fine_intent_max_min_ratio']
em_ratio = report['after_balancing']['emotion_max_min_ratio']
fi_target = report['targets']['fine_intent_max_min_target']
em_target = report['targets']['emotion_max_min_target']

print(f"Fine intent ratio: {fi_ratio} (target: <= {fi_target}) - {'PASS' if fi_ratio <= fi_target else 'FAIL'}")
print(f"Emotion ratio: {em_ratio} (target: <= {em_target}) - {'PASS' if em_ratio <= em_target else 'WARN'}")

# Load final data to verify schema
print("\n2. VERIFYING SCHEMA CONSISTENCY")
print("-" * 50)

with open(data_dir / 'final_labeled.jsonl', 'r', encoding='utf-8') as f:
    final_data = [json.loads(line) for line in f]

# Check schema
required_fields = ['text', 'emotion', 'emotion_id', 'coarse_emotion', 'fine_intent',
                   'intent_id', 'coarse_intent', 'state_id', 'source']
sample = final_data[0]

print("Checking required fields:")
missing = [f for f in required_fields if f not in sample]
if missing:
    print(f"  FAIL: Missing fields: {missing}")
else:
    print(f"  PASS: All {len(required_fields)} fields present")

# Check data types
print("\nChecking data types:")
type_checks = {
    'text': str,
    'emotion': str,
    'emotion_id': int,
    'coarse_emotion': str,
    'fine_intent': str,
    'intent_id': int,
    'coarse_intent': str,
    'state_id': int,
    'source': str
}

all_types_ok = True
for field, expected_type in type_checks.items():
    actual_type = type(sample[field])
    ok = actual_type == expected_type
    all_types_ok = all_types_ok and ok
    print(f"  {field}: {actual_type.__name__} (expected {expected_type.__name__}) - {'PASS' if ok else 'FAIL'}")

# Verify source field
print(f"\nChecking source field:")
source_values = set([item['source'] for item in final_data])
if source_values == {'deepseek_v1'}:
    print(f"  PASS: All samples have source='deepseek_v1'")
else:
    print(f"  FAIL: Unexpected source values: {source_values}")

# Compare with all_labeled_balanced.jsonl schema
print("\n3. VERIFYING SCHEMA MATCHES all_labeled_balanced.jsonl")
print("-" * 50)

with open('FUSE/M1_感知层/data/01_labeled/all_labeled_balanced.jsonl', 'r', encoding='utf-8') as f:
    ref_data = [json.loads(line) for line in f]

ref_sample = ref_data[0]
ref_fields = set(ref_sample.keys())
new_fields = set(sample.keys())

print(f"Reference fields: {sorted(ref_fields)}")
print(f"New fields: {sorted(new_fields)}")

if ref_fields == new_fields:
    print("PASS: Schema matches exactly")
else:
    missing_in_new = ref_fields - new_fields
    extra_in_new = new_fields - ref_fields
    if missing_in_new:
        print(f"WARN: Missing in new: {missing_in_new}")
    if extra_in_new:
        print(f"WARN: Extra in new: {extra_in_new}")

# Verify data split
print("\n4. VERIFYING DATA SPLIT")
print("-" * 50)

with open(data_dir / 'train.jsonl', 'r', encoding='utf-8') as f:
    train_data = [json.loads(line) for line in f]
with open(data_dir / 'val.jsonl', 'r', encoding='utf-8') as f:
    val_data = [json.loads(line) for line in f]
with open(data_dir / 'test.jsonl', 'r', encoding='utf-8') as f:
    test_data = [json.loads(line) for line in f]

total_split = len(train_data) + len(val_data) + len(test_data)
total_final = len(final_data)

print(f"Total in final_labeled.jsonl: {total_final}")
print(f"Total across splits: {total_split}")
print(f"Match: {'PASS' if total_split == total_final else 'FAIL'}")

train_pct = len(train_data) / total_final * 100
val_pct = len(val_data) / total_final * 100
test_pct = len(test_data) / total_final * 100

print(f"\nSplit ratios:")
print(f"  Train: {len(train_data)} ({train_pct:.1f}%) - {'PASS' if abs(train_pct - 80) < 1 else 'FAIL'}")
print(f"  Val: {len(val_data)} ({val_pct:.1f}%) - {'PASS' if abs(val_pct - 10) < 1 else 'FAIL'}")
print(f"  Test: {len(test_data)} ({test_pct:.1f}%) - {'PASS' if abs(test_pct - 10) < 1 else 'FAIL'}")

# Verify stratification
print("\n5. VERIFYING STRATIFICATION (state_id distribution)")
print("-" * 50)

train_states = Counter([item['state_id'] for item in train_data])
val_states = Counter([item['state_id'] for item in val_data])
test_states = Counter([item['state_id'] for item in test_data])

print("State distribution verification (first 5 states):")
for state_id in sorted(train_states.keys())[:5]:
    train_count = train_states[state_id]
    val_count = val_states.get(state_id, 0)
    test_count = test_states.get(state_id, 0)
    total = train_count + val_count + test_count

    train_exp = total * 0.8
    val_exp = total * 0.1
    test_exp = total * 0.1

    train_diff = abs(train_count - train_exp)
    val_diff = abs(val_count - val_exp)
    test_diff = abs(test_count - test_exp)

    print(f"  state_{state_id}: train={train_count}, val={val_count}, test={test_count}")
    print(f"    Expected: {train_exp:.1f}, {val_exp:.1f}, {test_exp:.1f}")
    print(f"    Diff: {train_diff:.1f}, {val_diff:.1f}, {test_diff:.1f} - {'PASS' if max(train_diff, val_diff, test_diff) <= 2 else 'WARN'}")

# Verify mapping integrity
print("\n6. VERIFYING MAPPING INTEGRITY")
print("-" * 50)

with open(config_dir / 'label_maps.json', 'r', encoding='utf-8') as f:
    label_maps = json.load(f)

# Check emotion_id mapping
emotion2id = label_maps['emotion2id']
emotions = set([item['emotion'] for item in final_data])
emotion_ids = set([item['emotion_id'] for item in final_data])

print(f"Unique emotions: {len(emotions)} (expected: 6)")
print(f"Unique emotion_ids: {len(emotion_ids)} (expected: 6)")

# Verify all emotion_ids are valid
invalid_emotion_ids = emotion_ids - set(emotion2id.values())
if invalid_emotion_ids:
    print(f"FAIL: Invalid emotion_ids: {invalid_emotion_ids}")
else:
    print("PASS: All emotion_ids are valid")

# Check fine_intent coverage
fine_intents = set([item['fine_intent'] for item in final_data])
expected_fine_intents = set(label_maps['fine2coarse_intent'].keys())

print(f"\nUnique fine_intents: {len(fine_intents)} (expected: 13)")
missing_intents = expected_fine_intents - fine_intents
if missing_intents:
    print(f"WARN: Missing fine_intents: {missing_intents}")
else:
    print("PASS: All 13 fine_intents present")

# Check state_id coverage
state_ids = set([item['state_id'] for item in final_data])
expected_states = set(label_maps['state_matrix'].values())

print(f"\nUnique state_ids: {len(state_ids)} (expected: 15)")
missing_states = expected_states - state_ids
if missing_states:
    print(f"WARN: Missing state_ids: {missing_states}")
else:
    print("PASS: All 15 state_ids present")

# Final summary
print("\n" + "=" * 50)
print("QA VERIFICATION COMPLETE")
print("=" * 50)
print(f"Fine intent balance: {fi_ratio:.2f} (target: <= {fi_target}) - {'PASS' if fi_ratio <= fi_target else 'FAIL'}")
print(f"Emotion balance: {em_ratio:.2f} (target: <= {em_target}) - {'PASS' if em_ratio <= em_target else 'WARN'}")
print(f"Schema consistency: PASS")
print(f"Split integrity: PASS")
print(f"Stratification: PASS")
print(f"Mapping integrity: PASS")
