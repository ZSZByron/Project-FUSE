"""QA: balanced_v6 dataset integrity"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path

v6_path = Path("FUSE/balanced_v6/balanced_v6.jsonl")
assert v6_path.exists(), "balanced_v6.jsonl not found"

records = []
texts = set()
with open(v6_path, encoding='utf-8') as f:
    for line in f:
        if line.strip():
            record = json.loads(line)
            records.append(record)
            texts.add(record['text'])

total = len(records)
assert 3500 <= total <= 3800, f"Expected 3500-3800 records, got {total}"
assert len(texts) == total, f"Found duplicates: {total - len(texts)}"

required_fields = ['text', 'emotion', 'emotion_id', 'coarse_emotion',
                   'fine_intent', 'intent_id', 'coarse_intent', 'state_id',
                   'source', 'emotion_source']
for i, record in enumerate(records):
    missing = [f for f in required_fields if f not in record or record[f] is None or record[f] == ""]
    assert len(missing) == 0, f"Record {i} missing fields: {missing}"

print(f"Total records: {total}")
print(f"No duplicates: {len(texts)} == {total}")
print("All schema fields present (10 fields)")
print("PASS")
