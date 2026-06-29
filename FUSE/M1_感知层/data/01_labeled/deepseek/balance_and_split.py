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
    else:
        print(f"Warning: No emotion found for text: {item['text'][:50]}...")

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
        print(f"{intent}: {count} (< 50) → KEEP ALL")
    elif count > 150:
        # Majority class: undersample to target_max_size
        sampled = random.sample(items, min(target_max_size, count))
        balanced_by_intent[intent] = sampled
        print(f"{intent}: {count} (> 150) → UNDERSAMPLE to {len(sampled)}")
    else:
        # Middle class: keep all (or cap if exceeds target_max_size)
        if count > target_max_size:
            sampled = random.sample(items, target_max_size)
            balanced_by_intent[intent] = sampled
            print(f"{intent}: {count} (middle but > target) → CAP to {len(sampled)}")
        else:
            balanced_by_intent[intent] = items
            print(f"{intent}: {count} (middle) → KEEP ALL")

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

print(f"\n=== BALANCING COMPLETE ===")
print(f"Final dataset size: {len(balanced_data)} samples")
print(f"Fine intent ratio: {max_fi_bal/min_fi_bal:.2f} (target: <= 3.0)")
print(f"Emotion ratio: {max_em_bal/min_em_bal:.2f} (target: <= 4.0)")
