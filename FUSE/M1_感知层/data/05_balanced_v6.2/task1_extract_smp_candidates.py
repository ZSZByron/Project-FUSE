#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Task 1: SMP候选提取与去重

提取所有SMP记录，过滤掉balanced_v5中已有的文本，按(fine_intent, pred_emotion)单元格分组，
按置信度排序输出候选集。
"""

import json
import csv
from pathlib import Path
from collections import defaultdict


def main():
    # Paths
    smp_csv = Path('data/processed/smp_labeled_with_fine.csv')
    balanced_v5 = Path('data_rebalance_v3/augment_v4/balanced_v5.jsonl')
    label_maps = Path('configs/label_maps.json')

    output_dir = Path('balanced_v6')
    output_dir.mkdir(exist_ok=True)

    candidates_file = output_dir / 'smp_candidates_deduped.jsonl'
    counts_file = output_dir / 'smp_candidate_counts.json'

    # Step 1: Build deduplication set from balanced_v5
    print("Building deduplication set from balanced_v5.jsonl...")
    v5_texts = set()
    with open(balanced_v5, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                v5_texts.add(record['text'])
    print(f"  Loaded {len(v5_texts)} unique texts from balanced_v5.jsonl")

    # Step 2: Load label maps for validation
    print("Loading label maps...")
    with open(label_maps, encoding='utf-8') as f:
        label_maps_data = json.load(f)

    fine2coarse_emotion = label_maps_data['fine2coarse_emotion']
    fine2coarse_intent = label_maps_data['fine2coarse_intent']
    print(f"  Loaded label maps")

    # Step 3: Extract and filter SMP records
    print("Extracting SMP records...")
    smp_records = []
    with open(smp_csv, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row['text']
            # Dedup against balanced_v5
            if text not in v5_texts:
                smp_records.append({
                    'text': row['text'],
                    'fine_intent': row['fine_intent'],
                    'pred_emotion': row['pred_emotion'],
                    'emo_confidence': float(row['emo_confidence']),
                    'int_confidence': float(row['int_confidence']),
                    'smp_id': row['smp_id'],
                    'source': row['source']
                })
    print(f"  Extracted {len(smp_records)} candidates after deduplication")

    # Step 4: Group by (fine_intent, pred_emotion) cells
    print("Grouping candidates by cells...")
    cell_groups = defaultdict(list)
    for record in smp_records:
        cell_key = f"{record['fine_intent']}_{record['pred_emotion']}"
        cell_groups[cell_key].append(record)
    print(f"  Found {len(cell_groups)} unique cells")

    # Step 5: Sort each cell by confidence (emo_confidence + int_confidence)
    print("Sorting candidates by confidence...")
    for cell_key in cell_groups:
        cell_groups[cell_key].sort(
            key=lambda r: r['emo_confidence'] + r['int_confidence'],
            reverse=True
        )

    # Step 6: Write output files
    print("Writing output files...")

    # Write candidates deduped
    with open(candidates_file, 'w', encoding='utf-8') as f:
        for cell_key in sorted(cell_groups.keys()):
            for record in cell_groups[cell_key]:
                output_record = {
                    'text': record['text'],
                    'emotion': record['pred_emotion'],
                    'fine_intent': record['fine_intent'],
                    'emo_confidence': record['emo_confidence'],
                    'int_confidence': record['int_confidence'],
                    'smp_id': record['smp_id'],
                    'source': record['source'],
                    'cell': cell_key
                }
                f.write(json.dumps(output_record, ensure_ascii=False) + '\n')
    print(f"  Wrote {candidates_file}")

    # Write counts
    counts = {}
    for cell_key in sorted(cell_groups.keys()):
        counts[cell_key] = len(cell_groups[cell_key])

    with open(counts_file, 'w', encoding='utf-8') as f:
        json.dump(counts, f, ensure_ascii=False, indent=2)
    print(f"  Wrote {counts_file}")

    print("\n✓ Task 1 complete!")
    print(f"  Total candidates: {len(smp_records)}")
    print(f"  Cells with counts: {len(counts)}")


if __name__ == '__main__':
    main()
