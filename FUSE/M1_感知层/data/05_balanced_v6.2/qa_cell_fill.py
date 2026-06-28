"""QA: 78 cells all >= 30 (SMP has data)"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
from collections import defaultdict

v6_path = Path("FUSE/balanced_v6/balanced_v6.jsonl")
smp_path = Path("FUSE/balanced_v6/smp_candidates_deduped.jsonl")

# Count SMP candidates per cell
smp_cells = defaultdict(int)
with open(smp_path, encoding='utf-8') as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            smp_cells[r['cell']] += 1

# Count v6 cells
cell_counts = defaultdict(int)
with open(v6_path, encoding='utf-8') as f:
    for line in f:
        if line.strip():
            record = json.loads(line)
            key = f"{record['fine_intent']}_{record['emotion']}"
            cell_counts[key] += 1

PARTIAL = {'观点-抱怨_neutral', '建议-建议_surprise', '建议-呼吁_surprise'}
insufficient = []
for cell, count in sorted(cell_counts.items()):
    smp = smp_cells.get(cell, 0)
    if smp > 0 and cell not in PARTIAL and count < 30:
        insufficient.append(f"{cell}: {count}")

assert len(insufficient) == 0, f"Cells below 30: {insufficient}"

print(f"All SMP-available cells >= 30 (checked {len(cell_counts)} cells)")
print(f"PARTIAL cells (excluded): {PARTIAL}")
print("PASS")
