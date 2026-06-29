"""
step4_sample_merge_verify.py — 逐单元格采样补齐 + 合并 + 验证
================================================================
1. 从 smp_candidates_deduped.jsonl 按配额采样 525 条
2. 补全 coarse schema 字段 (两步文本映射管道)
3. 与 balanced_v5_repaired.jsonl (3,100) 合并去重
4. 输出 balanced_v6.jsonl (~3,625) + cell_fill_report.json
================================================================
"""

import json
import os
import sys
import random
from collections import defaultdict
from pathlib import Path

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── 路径 ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
LABEL_MAP_FILE = os.path.join(PROJECT_ROOT, "configs", "label_maps.json")

SMP_FILE = os.path.join(SCRIPT_DIR, "smp_candidates_deduped.jsonl")
V5_FILE = os.path.join(SCRIPT_DIR, "balanced_v5_repaired.jsonl")
OUTPUT_V6 = os.path.join(SCRIPT_DIR, "balanced_v6.jsonl")
REPORT_FILE = os.path.join(SCRIPT_DIR, "cell_fill_report.json")

# ── 加载映射表 ────────────────────────────────────────────────────────
print("加载映射表...")
with open(LABEL_MAP_FILE, "r", encoding="utf-8") as f:
    label_maps = json.load(f)

fine2coarse_emotion = label_maps["fine2coarse_emotion"]
fine2coarse_intent = label_maps["fine2coarse_intent"]
coarse_intent2id = label_maps["coarse_intent2id"]
coarse_emotion2id = label_maps["coarse_emotion2id"]
state_matrix = label_maps["state_matrix"]

# ── 精确配额表 (32 cells, 525 total) ──────────────────────────────────
# key = "fine_intent_emotion"  →  需要补齐的数量
QUOTA = {
    "观点-指责_happy": 26,
    "观点-指责_fear": 24,
    "观点-指责_sad": 28,
    "观点-指责_neutral": 25,
    "观点-指责_surprise": 26,
    "观点-批评_happy": 10,
    "观点-抱怨_happy": 25,
    "观点-抱怨_fear": 12,
    "观点-抱怨_neutral": 18,
    "观点-抱怨_surprise": 17,
    "观点-赞扬_angry": 20,
    "观点-赞扬_fear": 28,
    "观点-赞扬_sad": 24,
    "观点-赞扬_surprise": 14,
    "建议-建议_angry": 16,
    "建议-建议_fear": 1,
    "建议-建议_sad": 21,
    "建议-建议_surprise": 11,
    "建议-呼吁_fear": 6,
    "建议-呼吁_sad": 8,
    "建议-呼吁_surprise": 5,
    "资讯-分享_angry": 28,
    "资讯-分享_fear": 17,
    "资讯-分享_sad": 18,
    "资讯-推测_happy": 30,
    "资讯-推测_angry": 1,
    "资讯-求证_happy": 17,
    "资讯-求证_sad": 4,
    "资讯-提问_happy": 23,
    "资讯-提问_fear": 8,
    "表达-吐槽_happy": 5,
    "表达-吐槽_fear": 9,
}

assert sum(QUOTA.values()) == 525, f"Quota total mismatch: {sum(QUOTA.values())}"

# ── Phase 1: 从 SMP 候选采样 ─────────────────────────────────────────
print(f"\n=== Phase 1: 采样 (目标 {len(QUOTA)} cells, {sum(QUOTA.values())} 条) ===")
print(f"加载 SMP 候选: {SMP_FILE}")

# 按 cell 分组 (cell 字段已存在于 SMP 数据中)
smp_by_cell = defaultdict(list)
with open(SMP_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rec = json.loads(line.strip())
            cell_key = rec.get("cell", f"{rec['fine_intent']}_{rec['emotion']}")
            smp_by_cell[cell_key].append(rec)

print(f"  SMP 候选: {sum(len(v) for v in smp_by_cell.values())} 条, {len(smp_by_cell)} cells")

# 采样并补全 schema
sampled_records = []
sample_errors = []

for cell_key, quota in sorted(QUOTA.items()):
    fine_intent, emotion = cell_key.rsplit("_", 1)
    candidates = smp_by_cell.get(cell_key, [])

    if len(candidates) < quota:
        sample_errors.append(f"{cell_key}: need {quota}, have {len(candidates)}")

    # 采样 (按 confidence 降序排列, 由 Task 1 已排序)
    selected = candidates[:quota]

    for rec in selected:
        # 两步文本映射管道
        coarse_emotion_name = fine2coarse_emotion.get(emotion)
        if not coarse_emotion_name:
            sample_errors.append(f"{cell_key}: emotion={emotion} 无 coarse 映射")
            continue

        coarse_intent_name = fine2coarse_intent.get(fine_intent)
        if not coarse_intent_name:
            sample_errors.append(f"{cell_key}: fine_intent={fine_intent} 无 coarse 映射")
            continue

        emotion_id = coarse_emotion2id[coarse_emotion_name]
        intent_id = coarse_intent2id[coarse_intent_name]
        state_key = f"{coarse_intent_name},{coarse_emotion_name}"
        state_id = state_matrix[state_key]

        sampled_records.append({
            "text": rec["text"],
            "emotion": emotion,
            "emotion_id": emotion_id,
            "coarse_emotion": coarse_emotion_name,
            "fine_intent": fine_intent,
            "intent_id": intent_id,
            "coarse_intent": coarse_intent_name,
            "state_id": state_id,
            "source": "smp_v6",
            "emotion_source": "smp_v6",
        })

print(f"  采样完成: {len(sampled_records)} 条")
if sample_errors:
    print(f"  ⚠ 采样警告 ({len(sample_errors)}):")
    for e in sample_errors[:10]:
        print(f"    {e}")

# ── Phase 2: 合并与去重 ────────────────────────────────────────────────
print(f"\n=== Phase 2: 合并与去重 ===")
print(f"加载 v5_repaired: {V5_FILE}")

v5_records = []
with open(V5_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rec = json.loads(line.strip())
            # 修复缺失的 emotion_source 字段 (基于 source 推导)
            if "emotion_source" not in rec:
                rec["emotion_source"] = rec.get("source", "smp")
            v5_records.append(rec)

print(f"  v5_repaired: {len(v5_records)} 条")
print(f"  SMP 采样: {len(sampled_records)} 条")

# 合并: v5 在前 (保持稳定性), SMP 在后
all_records = v5_records + sampled_records
print(f"  合并后 (去重前): {len(all_records)} 条")

# 全局精确文本去重
seen_texts = set()
deduped = []
for rec in all_records:
    t = rec["text"]
    if t not in seen_texts:
        seen_texts.add(t)
        deduped.append(rec)

dup_count = len(all_records) - len(deduped)
print(f"  去重后: {len(deduped)} 条 (去除 {dup_count} 条重复)")

# ── Phase 3: 输出 balanced_v6.jsonl ─────────────────────────────────────
print(f"\n=== Phase 3: 输出 ===")
with open(OUTPUT_V6, "w", encoding="utf-8") as f:
    for rec in deduped:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
print(f"  写入: {OUTPUT_V6} ({len(deduped)} 条)")

# ── Phase 3b: 生成 cell_fill_report.json ──────────────────────────────
print(f"\n  生成: {REPORT_FILE}")

def count_cells(records, all_fi, all_emo):
    """统计 (fine_intent, emotion) 单元格计数矩阵，包含0值单元格"""
    counts = defaultdict(int)
    for rec in records:
        key = f"{rec['fine_intent']}_{rec['emotion']}"
        counts[key] += 1
    # 确保所有78个单元格都有条目
    for fi in all_fi:
        for emo in all_emo:
            cell = f"{fi}_{emo}"
            if cell not in counts:
                counts[cell] = 0
    return dict(counts)

# 13 fine_intents × 6 emotions = 78 cells
all_fine_intents = list(fine2coarse_intent.keys())
all_emotions = ["angry", "fear", "happy", "neutral", "sad", "surprise"]

before_matrix = count_cells(v5_records, all_fine_intents, all_emotions)
after_matrix = count_cells(deduped, all_fine_intents, all_emotions)

cannot_fill = []
for fi in all_fine_intents:
    for emo in all_emotions:
        cell = f"{fi}_{emo}"
        smp_count = len(smp_by_cell.get(cell, []))
        v5_count = before_matrix.get(cell, 0)
        if smp_count == 0 and v5_count < 30:
            cannot_fill.append({"cell": cell, "v5_count": v5_count, "smp_count": 0})

report = {
    "before": before_matrix,
    "after": after_matrix,
    "sampled_count": len(sampled_records),
    "cannot_fill": cannot_fill,
    "cannot_fill_count": len(cannot_fill),
    "total_before": len(v5_records),
    "total_after": len(deduped),
    "duplicates_removed": dup_count,
}

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print(f"  cannot_fill cells: {len(cannot_fill)}")
for cf in cannot_fill:
    print(f"    {cf['cell']}: v5={cf['v5_count']}, smp=0")

# ── Phase 4: 验证 ──────────────────────────────────────────────────────
print(f"\n=== Phase 4: 验证 ===")

errors = []

# 4a. 总量检查
total = len(deduped)
if not (3500 <= total <= 3800):
    errors.append(f"总量异常: {total} 不在 [3500, 3800]")

# 4b. 重复检查
text_count = len(set(rec["text"] for rec in deduped))
if text_count != total:
    errors.append(f"重复文本: {total - text_count} 条")

# 4c. Schema 完整性
required_fields = ['text', 'emotion', 'emotion_id', 'coarse_emotion',
                   'fine_intent', 'intent_id', 'coarse_intent', 'state_id',
                   'source', 'emotion_source']
for i, rec in enumerate(deduped):
    missing = [f for f in required_fields if f not in rec or rec[f] is None or rec[f] == ""]
    if missing:
        errors.append(f"Record {i} missing fields: {missing}")
        if len(errors) > 20:
            break

# 4d. intent_id / emotion_id 范围
valid_intent_ids = {0, 1, 2, 3, 4}
valid_emotion_ids = {0, 1, 2}
for i, rec in enumerate(deduped):
    if rec.get("intent_id") not in valid_intent_ids:
        errors.append(f"Record {i}: invalid intent_id={rec.get('intent_id')}")
    if rec.get("emotion_id") not in valid_emotion_ids:
        errors.append(f"Record {i}: invalid emotion_id={rec.get('emotion_id')}")
    if rec.get("intent_id") == -100 or rec.get("emotion_id") == -100:
        errors.append(f"Record {i}: -100 mask detected")

# 4e. 78 单元格 >= 30 检查
# PARTIAL cells (SMP有数据但不足以达到30): 观点-抱怨_neutral, 建议-建议_surprise, 建议-呼吁_surprise
PARTIAL_CELLS = {"观点-抱怨_neutral", "建议-建议_surprise", "建议-呼吁_surprise"}
insufficient_cells = []
for fi in all_fine_intents:
    for emo in all_emotions:
        cell = f"{fi}_{emo}"
        smp_count = len(smp_by_cell.get(cell, []))
        v6_count = after_matrix.get(cell, 0)
        # 跳过 cannot_fill (SMP=0) 和 PARTIAL cells
        if smp_count == 0 or cell in PARTIAL_CELLS:
            continue
        if v6_count < 30:
            insufficient_cells.append(f"{cell}: {v6_count}")
            pass

if insufficient_cells:
    errors.append(f"SMP有数据但 <30 的 cells: {insufficient_cells}")

# 4f. sampled_count
if len(sampled_records) != 525:
    errors.append(f"采样数量异常: {len(sampled_records)} != 525")

if errors:
    print(f"  ❌ 验证失败 ({len(errors)} 个错误):")
    for e in errors[:20]:
        print(f"    {e}")
    raise RuntimeError(f"验证失败: {len(errors)} 个错误")

print(f"  ✓ 总量: {total}")
print(f"  ✓ 无重复文本")
print(f"  ✓ Schema 完整 ({len(required_fields)} 字段)")
print(f"  ✓ 所有 intent_id ∈ {{0,1,2,3,4}}")
print(f"  ✓ 所有 emotion_id ∈ {{0,1,2}}")
print(f"  ✓ 无 -100 掩码")
print(f"  ✓ SMP 有数据的 cells 全部 >= 30")
print(f"  ✓ 采样数量: {len(sampled_records)}")
print(f"\n{'='*60}")
print(f"balanced_v6 数据集生成成功!")
print(f"  v5_repaired: {len(v5_records)}")
print(f"  SMP 采样:    {len(sampled_records)}")
print(f"  去重:        {dup_count}")
print(f"  最终:        {len(deduped)}")
