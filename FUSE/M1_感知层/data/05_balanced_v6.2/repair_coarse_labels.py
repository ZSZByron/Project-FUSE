#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
balanced_v5 coarse标签修复脚本
修复881条记录中缺失的 coarse_intent 和 coarse_emotion 标签
"""

import json
from pathlib import Path

# ── 路径配置 ────────────────────────────────────────────────────────
input_path = Path("FUSE/M1_感知层/data/02_balanced_v5/v3_rebalance/augment_v4/balanced_v5.jsonl")
output_path = Path("FUSE/balanced_v6/balanced_v5_repaired.jsonl")
config_path = Path("FUSE/configs/label_maps.json")

# ── 加载映射表 ────────────────────────────────────────────────────────
with open(config_path, encoding='utf-8') as f:
    label_maps = json.load(f)

fine2coarse_intent = label_maps['fine2coarse_intent']
fine2coarse_emotion = label_maps['fine2coarse_emotion']
coarse_intent2id = label_maps['coarse_intent2id']
coarse_emotion2id = label_maps['coarse_emotion2id']
state_matrix = label_maps['state_matrix']

# ── 读取所有记录 ───────────────────────────────────────────────────────
records = []
with open(input_path, encoding='utf-8') as f:
    for line in f:
        if line.strip():
            records.append(json.loads(line))

print(f"读取记录数: {len(records)}")

# ── 统计需要修复的记录 ───────────────────────────────────────────────────
need_repair = 0
already_complete = 0

for rec in records:
    has_coarse_intent = bool(rec.get('coarse_intent'))
    has_coarse_emotion = bool(rec.get('coarse_emotion'))
    if has_coarse_intent and has_coarse_emotion:
        already_complete += 1
    else:
        need_repair += 1

print(f"已有完整coarse标签: {already_complete}")
print(f"需要修复: {need_repair}")

# ── 修复记录 ───────────────────────────────────────────────────────────
repaired_records = []
repair_count = 0
error_count = 0

for i, rec in enumerate(records):
    # 复制原记录
    new_rec = rec.copy()

    # ── 修复 coarse_intent ──
    if not rec.get('coarse_intent'):
        fine_intent = rec.get('fine_intent')
        if fine_intent and fine_intent in fine2coarse_intent:
            new_rec['coarse_intent'] = fine2coarse_intent[fine_intent]
            repair_count += 1
        else:
            print(f"警告 [{i}]: fine_intent='{fine_intent}' 无映射")
            error_count += 1
            continue

    # ── 修复 coarse_emotion ──
    if not rec.get('coarse_emotion'):
        emotion = rec.get('emotion')
        if emotion and emotion in fine2coarse_emotion:
            new_rec['coarse_emotion'] = fine2coarse_emotion[emotion]
            repair_count += 1
        else:
            print(f"警告 [{i}]: emotion='{emotion}' 无映射")
            error_count += 1
            continue

    # ── 更新 intent_id (如果 coarse_intent 改变了) ──
    coarse_intent = new_rec.get('coarse_intent')
    if coarse_intent in coarse_intent2id:
        new_rec['intent_id'] = coarse_intent2id[coarse_intent]
    else:
        print(f"警告 [{i}]: coarse_intent='{coarse_intent}' 无ID映射")
        error_count += 1
        continue

    # ── 更新 emotion_id (如果 coarse_emotion 改变了) ──
    coarse_emotion = new_rec.get('coarse_emotion')
    if coarse_emotion in coarse_emotion2id:
        new_rec['emotion_id'] = coarse_emotion2id[coarse_emotion]
    else:
        print(f"警告 [{i}]: coarse_emotion='{coarse_emotion}' 无ID映射")
        error_count += 1
        continue

    # ── 更新 state_id ──
    state_key = f"{coarse_intent},{coarse_emotion}"
    if state_key in state_matrix:
        new_rec['state_id'] = state_matrix[state_key]
    else:
        print(f"警告 [{i}]: state_key='{state_key}' 不在 state_matrix 中")
        error_count += 1
        continue

    repaired_records.append(new_rec)

print(f"\n修复完成:")
print(f"  成功修复: {len(repaired_records)} 条")
print(f"  标签更新次数: {repair_count}")
print(f"  错误: {error_count}")

# ── 写入输出文件 ───────────────────────────────────────────────────────
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, 'w', encoding='utf-8') as f:
    for rec in repaired_records:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')

print(f"\n输出文件: {output_path}")
print(f"记录数: {len(repaired_records)}")

# ── 验证输出 ───────────────────────────────────────────────────────────
print("\n=== 验证 ===")

# 验证总数
assert len(repaired_records) == 3100, f"期望3100条，实际{len(repaired_records)}条"
print(f"✓ 记录总数: {len(repaired_records)}")

# 验证所有记录都有完整coarse标签
missing = 0
for rec in repaired_records:
    if not rec.get('coarse_intent') or not rec.get('coarse_emotion'):
        missing += 1

assert missing == 0, f"仍有{missing}条记录缺少coarse标签"
print(f"✓ 所有记录都有完整coarse标签")

# 验证state_id有效性
invalid_state = 0
valid_states = set(state_matrix.values())
for rec in repaired_records:
    if rec['state_id'] not in valid_states:
        invalid_state += 1
        print(f"  无效state_id: {rec['state_id']}")

assert invalid_state == 0, f"有{invalid_state}条记录的state_id无效"
print(f"✓ 所有state_id都有效")

print("\n✅ 修复完成并验证通过!")
