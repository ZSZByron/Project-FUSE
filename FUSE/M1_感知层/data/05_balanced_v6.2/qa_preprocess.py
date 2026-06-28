"""QA: preprocess_v6 execution and verification"""
import json, sys, os
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path

# Run preprocess
result = os.popen('cd FUSE/balanced_v6 && ..\\..\\FUSE\\fuse_env\\Scripts\\python.exe preprocess_v6.py 2>&1').read()
print("Preprocess output:")
print(result)

# Verify output files
for split in ['train', 'val', 'test']:
    split_path = Path(f"FUSE/balanced_v6/data/{split}.jsonl")
    assert split_path.exists(), f"{split}.jsonl not generated"

# Verify no -100 masks in train data
with open("FUSE/balanced_v6/data/train.jsonl", encoding='utf-8') as f:
    for i, line in enumerate(f):
        if line.strip():
            record = json.loads(line)
            intent_id = record.get('intent_id')
            emotion_id = record.get('emotion_id')
            assert intent_id != -100, f"Found -100 intent_id mask at line {i}"
            assert emotion_id != -100, f"Found -100 emotion_id mask at line {i}"
            assert intent_id in {0,1,2,3,4}, f"Invalid intent_id: {intent_id}"
            assert emotion_id in {0,1,2}, f"Invalid emotion_id: {emotion_id}"

# Verify split ratios
train_lines = sum(1 for _ in open("FUSE/balanced_v6/data/train.jsonl", encoding='utf-8'))
val_lines = sum(1 for _ in open("FUSE/balanced_v6/data/val.jsonl", encoding='utf-8'))
test_lines = sum(1 for _ in open("FUSE/balanced_v6/data/test.jsonl", encoding='utf-8'))
total = train_lines + val_lines + test_lines

train_ratio = train_lines / total
val_ratio = val_lines / total
test_ratio = test_lines / total

assert 0.78 <= train_ratio <= 0.82, f"Train ratio {train_ratio:.2f} out of range"
assert 0.08 <= val_ratio <= 0.12, f"Val ratio {val_ratio:.2f} out of range"
assert 0.08 <= test_ratio <= 0.12, f"Test ratio {test_ratio:.2f} out of range"

print(f"\nVerification:")
print(f"Splits: train={train_lines}, val={val_lines}, test={test_lines}")
print(f"Ratios: train={train_ratio:.3f}, val={val_ratio:.3f}, test={test_ratio:.3f}")
print(f"Total: {total}")
print("PASS")
