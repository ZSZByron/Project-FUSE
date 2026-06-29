"""QA: cell_fill_report generation"""
import json, sys
sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path

report_path = Path("FUSE/balanced_v6/cell_fill_report.json")
assert report_path.exists(), "cell_fill_report.json not found"

with open(report_path, encoding='utf-8') as f:
    report = json.load(f)

assert 'before' in report, "Missing 'before' matrix"
assert 'after' in report, "Missing 'after' matrix"
assert 'sampled_count' in report, "Missing sampled_count"
assert 'cannot_fill' in report, "Missing cannot_fill list"

assert len(report['before']) == 78, f"Before matrix: {len(report['before'])} != 78"
assert len(report['after']) == 78, f"After matrix: {len(report['after'])} != 78"
assert report['sampled_count'] == 525, f"Expected 525, got {report['sampled_count']}"
assert len(report['cannot_fill']) == 5, f"Expected 5, got {len(report['cannot_fill'])}"

print(f"Report structure valid")
print(f"Sampled: {report['sampled_count']} records")
print(f"Cannot fill: {len(report['cannot_fill'])} cells")
for cf in report['cannot_fill']:
    print(f"  {cf['cell']}: v5={cf['v5_count']}, smp=0")
print(f"Total before: {report['total_before']}")
print(f"Total after: {report['total_after']}")
print("PASS")
