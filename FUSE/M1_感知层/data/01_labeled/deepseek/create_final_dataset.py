import json
from collections import Counter, defaultdict
from pathlib import Path
import random
from sklearn.model_selection import train_test_split

# Set random seed for reproducibility
random.seed(42)

# Load data
data_dir = Path('FUSE/M1_感知层/data/01_labeled/deepseek')
config_dir = Path('FUSE/configs')
processed_dir = Path('FUSE/M1_感知层/data/01_labeled')

# Read labeled_raw.jsonl
print("Loading data...")
with open(data_dir / 'labeled_raw.jsonl', 'r', encoding='utf-8') as f:
    raw_data = [json.loads(line) for line in f]

# Load label maps
with open(config_dir / 'label_maps.json', 'r', encoding='utf-8') as f:
    label_maps = json.load(f)

# Create text->emotion mapping from all_labeled_balanced.jsonl
print("Creating emotion mapping...")
with open(processed_dir / 'all_labeled_balanced.jsonl', 'r', encoding='utf-8') as f:
    balanced_data = [json.loads(line) for line in f]

text_to_emotion = {item['text']: item['emotion'] for item in balanced_data}

# Add emotion field to raw data
augmented_data = []
for item in raw_data:
    if item['text'] in text_to_emotion:
        item['emotion'] = text_to_emotion[item['text']]
        augmented_data.append(item)

print(f"Augmented {len(augmented_data)} samples with emotion field")

# Count distributions
fine_intent_counts = Counter([item['fine_intent'] for item in augmented_data])
emotion_counts = Counter([item['emotion'] for item in augmented_data])

print("\n=== BEFORE BALANCING ===")
print(f"\nFine intent distribution (13 classes):")
for intent, count in sorted(fine_intent_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {intent}: {count}")

max_fi = max(fine_intent_counts.values())
min_fi = min(fine_intent_counts.values())
print(f"\nMax/min ratio (fine_intent): {max_fi}/{min_fi} = {max_fi/min_fi:.2f}")

print(f"\nEmotion distribution (6 classes):")
for emotion, count in sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {emotion}: {count}")

max_em = max(emotion_counts.values())
min_em = min(emotion_counts.values())
print(f"\nMax/min ratio (emotion): {max_em}/{min_em} = {max_em/min_em:.2f}")

# Implement balancing strategy
print("\n=== APPLYING BALANCING STRATEGY ===")

# Group data by fine_intent
data_by_intent = defaultdict(list)
for item in augmented_data:
    data_by_intent[item['fine_intent']].append(item)

# Calculate target sizes for fine_intent balancing (max/min <= 3:1)
min_class_size = min(fine_intent_counts.values())
target_max_size = min_class_size * 3  # Target: max/min = 3:1

print(f"\nMin class size: {min_class_size}")
print(f"Target max size: {target_max_size} (to achieve 3:1 ratio)")

balanced_by_intent = {}
for intent, items in data_by_intent.items():
    count = len(items)

    if count < 50:
        # Minority class: keep all
        balanced_by_intent[intent] = items
        print(f"{intent}: {count} (< 50) -> KEEP ALL")
    elif count > 150:
        # Majority class: undersample to target_max_size
        sampled = random.sample(items, min(target_max_size, count))
        balanced_by_intent[intent] = sampled
        print(f"{intent}: {count} (> 150) -> UNDERSAMPLE to {len(sampled)}")
    else:
        # Middle class: keep all (or cap if exceeds target_max_size)
        if count > target_max_size:
            sampled = random.sample(items, target_max_size)
            balanced_by_intent[intent] = sampled
            print(f"{intent}: {count} (middle but > target) -> CAP to {len(sampled)}")
        else:
            balanced_by_intent[intent] = items
            print(f"{intent}: {count} (middle) -> KEEP ALL")

# Flatten balanced data
balanced_data = []
for intent, items in balanced_by_intent.items():
    balanced_data.extend(items)

# Verify fine_intent balance
balanced_fi_counts = Counter([item['fine_intent'] for item in balanced_data])
balanced_em_counts = Counter([item['emotion'] for item in balanced_data])

print("\n=== AFTER BALANCING ===")
print(f"\nFine intent distribution (13 classes):")
for intent, count in sorted(balanced_fi_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {intent}: {count}")

max_fi_bal = max(balanced_fi_counts.values())
min_fi_bal = min(balanced_fi_counts.values())
print(f"\nMax/min ratio (fine_intent): {max_fi_bal}/{min_fi_bal} = {max_fi_bal/min_fi_bal:.2f}")
print(f"Target achieved: {'YES' if max_fi_bal/min_fi_bal <= 3.0 else 'NO'}")

print(f"\nEmotion distribution (6 classes):")
for emotion, count in sorted(balanced_em_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {emotion}: {count}")

max_em_bal = max(balanced_em_counts.values())
min_em_bal = min(balanced_em_counts.values())
print(f"\nMax/min ratio (emotion): {max_em_bal}/{min_em_bal} = {max_em_bal/min_em_bal:.2f}")
print(f"Target achieved (<= 4:1): {'YES' if max_em_bal/min_em_bal <= 4.0 else 'NO'}")

print(f"\nTotal samples before balancing: {len(augmented_data)}")
print(f"Total samples after balancing: {len(balanced_data)}")

# Calculate class weights (inverse frequency) for training
print("\n=== CALCULATING CLASS WEIGHTS ===")
total_samples = len(balanced_data)
num_classes = 13

class_weights = {}
for intent, count in sorted(balanced_fi_counts.items()):
    weight = total_samples / (num_classes * count)
    class_weights[intent] = round(weight, 4)

print("\nFine intent class weights (inverse frequency):")
for intent, weight in sorted(class_weights.items(), key=lambda x: x[1], reverse=True):
    print(f"  {intent}: {weight}")

# Transform data to match schema
print("\n=== TRANSFORMING DATA TO FINAL SCHEMA ===")

# Get mapping functions
emotion2id = label_maps['emotion2id']
fine2coarse_emotion = label_maps['fine2coarse_emotion']
coarse_emotion2id = label_maps['coarse_emotion2id']
fine2coarse_intent = label_maps['fine2coarse_intent']
coarse_intent2id = label_maps['coarse_intent2id']
state_matrix = label_maps['state_matrix']

final_data = []
for item in balanced_data:
    emotion = item['emotion']
    fine_intent = item['fine_intent']
    coarse_emotion = fine2coarse_emotion[emotion]
    coarse_intent = fine2coarse_intent[fine_intent]

    # Calculate state_id
    state_key = f"{coarse_intent},{coarse_emotion}"
    state_id = state_matrix.get(state_key, -1)

    # Get intent_id (use -1 for "其它" class)
    if coarse_intent == "其它":
        intent_id = -1
    else:
        intent_id = coarse_intent2id[coarse_intent]

    record = {
        "text": item['text'],
        "emotion": emotion,
        "emotion_id": emotion2id[emotion],
        "coarse_emotion": coarse_emotion,
        "fine_intent": fine_intent,
        "intent_id": intent_id,
        "coarse_intent": coarse_intent,
        "state_id": state_id,
        "source": "deepseek_v1"
    }
    final_data.append(record)

print(f"Transformed {len(final_data)} records to final schema")

# Verify schema consistency
print("\n=== VERIFYING SCHEMA ===")
sample_record = final_data[0]
print("Sample record fields:", list(sample_record.keys()))

# Check all required fields are present
required_fields = ['text', 'emotion', 'emotion_id', 'coarse_emotion', 'fine_intent',
                   'intent_id', 'coarse_intent', 'state_id', 'source']
missing_fields = [f for f in required_fields if f not in sample_record]
if missing_fields:
    print(f"ERROR: Missing fields: {missing_fields}")
else:
    print("All required fields present: YES")

# Verify state_id mapping
state_id_counts = Counter([r['state_id'] for r in final_data])
print(f"\nState_id distribution (15 states):")
for state_id in sorted(state_id_counts.keys()):
    print(f"  state_{state_id}: {state_id_counts[state_id]}")

# Create train/val/test split (8:1:1, stratified by state_id)
print("\n=== CREATING TRAIN/VAL/TEST SPLIT ===")

# Extract state_ids for stratification
state_ids = [r['state_id'] for r in final_data]

# First split: 80% train, 20% temp
train_data, temp_data = train_test_split(
    final_data,
    test_size=0.2,
    random_state=42,
    stratify=state_ids
)

# Extract state_ids from temp for stratification
temp_state_ids = [r['state_id'] for r in temp_data]

# Second split: 10% val, 10% test (from 20% temp)
val_data, test_data = train_test_split(
    temp_data,
    test_size=0.5,
    random_state=42,
    stratify=temp_state_ids
)

print(f"Train: {len(train_data)} samples ({len(train_data)/len(final_data)*100:.1f}%)")
print(f"Val: {len(val_data)} samples ({len(val_data)/len(final_data)*100:.1f}%)")
print(f"Test: {len(test_data)} samples ({len(test_data)/len(final_data)*100:.1f}%)")

# Verify stratification
train_state_dist = Counter([r['state_id'] for r in train_data])
val_state_dist = Counter([r['state_id'] for r in val_data])
test_state_dist = Counter([r['state_id'] for r in test_data])

print("\nState distribution across splits (first 10 states):")
for state_id in sorted(train_state_dist.keys())[:10]:
    train_pct = train_state_dist[state_id] / sum(train_state_dist.values()) * 100
    val_pct = val_state_dist[state_id] / sum(val_state_dist.values()) * 100 if val_state_dist[state_id] > 0 else 0
    test_pct = test_state_dist[state_id] / sum(test_state_dist.values()) * 100 if test_state_dist[state_id] > 0 else 0
    print(f"  state_{state_id}: train={train_pct:.1f}%, val={val_pct:.1f}%, test={test_pct:.1f}%")

# Write final_labeled.jsonl
print("\n=== WRITING OUTPUT FILES ===")

# Shuffle final data for randomness
random.shuffle(final_data)

with open(data_dir / 'final_labeled.jsonl', 'w', encoding='utf-8') as f:
    for record in final_data:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
print(f"Written final_labeled.jsonl: {len(final_data)} samples")

# Write splits
with open(data_dir / 'train.jsonl', 'w', encoding='utf-8') as f:
    for record in train_data:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
print(f"Written train.jsonl: {len(train_data)} samples")

with open(data_dir / 'val.jsonl', 'w', encoding='utf-8') as f:
    for record in val_data:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
print(f"Written val.jsonl: {len(val_data)} samples")

with open(data_dir / 'test.jsonl', 'w', encoding='utf-8') as f:
    for record in test_data:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')
print(f"Written test.jsonl: {len(test_data)} samples")

# Generate balance_report.json
balance_report = {
    "metadata": {
        "total_samples": len(final_data),
        "num_fine_intents": 13,
        "num_emotions": 6,
        "num_states": 15,
        "source": "deepseek_v1",
        "balancing_strategy": "undersample majority classes to achieve max/min <= 3:1"
    },
    "before_balancing": {
        "fine_intent_distribution": dict(fine_intent_counts),
        "emotion_distribution": dict(emotion_counts),
        "fine_intent_max_min_ratio": round(max_fi / min_fi, 2),
        "emotion_max_min_ratio": round(max_em / min_em, 2)
    },
    "after_balancing": {
        "fine_intent_distribution": dict(balanced_fi_counts),
        "emotion_distribution": dict(balanced_em_counts),
        "fine_intent_max_min_ratio": round(max_fi_bal / min_fi_bal, 2),
        "emotion_max_min_ratio": round(max_em_bal / min_em_bal, 2)
    },
    "class_weights": class_weights,
    "data_split": {
        "train": {
            "samples": len(train_data),
            "percentage": round(len(train_data) / len(final_data) * 100, 1)
        },
        "val": {
            "samples": len(val_data),
            "percentage": round(len(val_data) / len(final_data) * 100, 1)
        },
        "test": {
            "samples": len(test_data),
            "percentage": round(len(test_data) / len(final_data) * 100, 1)
        }
    },
    "state_distribution": {
        "train": dict(train_state_dist),
        "val": dict(val_state_dist),
        "test": dict(test_state_dist)
    },
    "targets": {
        "fine_intent_max_min_target": 3.0,
        "emotion_max_min_target": 4.0,
        "fine_intent_achieved": max_fi_bal / min_fi_bal <= 3.0,
        "emotion_achieved": max_em_bal / min_em_bal <= 4.0
    }
}

with open(data_dir / 'balance_report.json', 'w', encoding='utf-8') as f:
    json.dump(balance_report, f, ensure_ascii=False, indent=2)
print(f"Written balance_report.json")

print("\n=== TASK COMPLETE ===")
print(f"Final dataset: {len(final_data)} samples")
print(f"Fine intent balance: {max_fi_bal/min_fi_bal:.2f} (target: <= 3.0) - {'PASS' if max_fi_bal/min_fi_bal <= 3.0 else 'FAIL'}")
print(f"Emotion balance: {max_em_bal/min_em_bal:.2f} (target: <= 4.0) - {'PASS' if max_em_bal/min_em_bal <= 4.0 else 'FAIL'}")
print(f"Data split: {len(train_data)} train / {len(val_data)} val / {len(test_data)} test")
print("\nOutput files:")
print(f"  - {data_dir / 'final_labeled.jsonl'}")
print(f"  - {data_dir / 'train.jsonl'}")
print(f"  - {data_dir / 'val.jsonl'}")
print(f"  - {data_dir / 'test.jsonl'}")
print(f"  - {data_dir / 'balance_report.json'}")
