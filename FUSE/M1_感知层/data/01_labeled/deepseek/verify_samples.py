import json
from pathlib import Path

# Read and verify sample from final_labeled.jsonl
data_dir = Path('FUSE/M1_感知层/data/01_labeled/deepseek')
with open(data_dir / 'final_labeled.jsonl', 'r', encoding='utf-8') as f:
    lines = f.readlines()[:5]

print('Sample records from final_labeled.jsonl:')
for i, line in enumerate(lines, 1):
    record = json.loads(line)
    print(f'\nRecord {i}:')
    print(f'  text: {record["text"][:50]}...')
    print(f'  emotion: {record["emotion"]} (id={record["emotion_id"]})')
    print(f'  coarse_emotion: {record["coarse_emotion"]}')
    print(f'  fine_intent: {record["fine_intent"]}')
    print(f'  intent_id: {record["intent_id"]}')
    print(f'  coarse_intent: {record["coarse_intent"]}')
    print(f'  state_id: {record["state_id"]}')
    print(f'  source: {record["source"]}')

# Verify no duplicates
print('\n\nChecking for duplicates...')
with open(data_dir / 'final_labeled.jsonl', 'r', encoding='utf-8') as f:
    all_records = [json.loads(line) for line in f]

texts = [r['text'] for r in all_records]
unique_texts = set(texts)
print(f'Total records: {len(all_records)}')
print(f'Unique texts: {len(unique_texts)}')
print(f'Duplicates: {len(all_records) - len(unique_texts)}')
