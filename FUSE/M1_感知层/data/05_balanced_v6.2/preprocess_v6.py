"""
preprocess_v6.py — 将 balanced_v6.jsonl 转换为 coarse 5类方案训练数据
================================================================================
本数据集为情绪不平衡版本: 预期正面~700/中性~1000/负面~1200+ (1:1.4:1.7)

映射管道（两步文本映射，避免 fine2coarse_intent_id 中的 -100 陷阱）:
  意图: coarse_intent (优先) 或 fine_intent → fine2coarse_intent → coarse_intent2id
  情绪: coarse_emotion (优先) 或 emotion → fine2coarse_emotion → coarse_emotion2id
  状态: state_matrix[f"{coarse_intent_name},{coarse_emotion_name}"]

输出字段契约 (对齐 dataset.py):
  text, emotion_id, intent_id, state_id, 数据编号

划分: 按 state_id 分层 8:1:1, random_state=42
================================================================================
"""

import json
import os
import random
from collections import Counter, defaultdict

# ── 路径配置 ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SOURCE_FILE = os.path.join(SCRIPT_DIR, "balanced_v6.2.jsonl")
LABEL_MAP_FILE = os.path.join(PROJECT_ROOT, "configs", "label_maps.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "data")
RANDOM_STATE = 42

# ── 加载映射表 ────────────────────────────────────────────────────────────
with open(LABEL_MAP_FILE, "r", encoding="utf-8") as f:
    label_maps = json.load(f)

fine2coarse_intent = label_maps["fine2coarse_intent"]       # 文本→文本
coarse_intent2id = label_maps["coarse_intent2id"]           # 文本→ID
fine2coarse_emotion = label_maps["fine2coarse_emotion"]     # 文本→文本
coarse_emotion2id = label_maps["coarse_emotion2id"]         # 文本→ID
state_matrix = label_maps["state_matrix"]

# ── 加载源数据 ────────────────────────────────────────────────────────────
print(f"加载源数据: {SOURCE_FILE}")
records = []
with open(SOURCE_FILE, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line.strip()))
print(f"  读取 {len(records)} 条原始记录")

# ── 两步文本映射管道 ──────────────────────────────────────────────────────
# CRITICAL: 绝不使用 fine2coarse_intent_id (含-100陷阱，会丢失465条"其它"样本)
errors = []
mapped = []

for i, rec in enumerate(records):
    # ── 意图映射 ──
    if rec.get("coarse_intent"):
        coarse_intent_name = rec["coarse_intent"]
    else:
        fine = rec.get("fine_intent")
        if fine and fine in fine2coarse_intent:
            coarse_intent_name = fine2coarse_intent[fine]
        else:
            errors.append((i, f"intent: fine_intent={fine} 无映射"))
            continue

    if coarse_intent_name not in coarse_intent2id:
        errors.append((i, f"intent: coarse_intent={coarse_intent_name} 无ID"))
        continue
    intent_id = coarse_intent2id[coarse_intent_name]

    # ── 情绪映射 ──
    if rec.get("coarse_emotion"):
        coarse_emotion_name = rec["coarse_emotion"]
    else:
        emo = rec.get("emotion")
        if emo and emo in fine2coarse_emotion:
            coarse_emotion_name = fine2coarse_emotion[emo]
        else:
            errors.append((i, f"emotion: emotion={emo} 无映射"))
            continue

    if coarse_emotion_name not in coarse_emotion2id:
        errors.append((i, f"emotion: coarse_emotion={coarse_emotion_name} 无ID"))
        continue
    emotion_id = coarse_emotion2id[coarse_emotion_name]

    # ── state_id ──
    state_key = f"{coarse_intent_name},{coarse_emotion_name}"
    if state_key not in state_matrix:
        errors.append((i, f"state: key={state_key} 不在 state_matrix"))
        continue
    state_id = state_matrix[state_key]

    mapped.append({
        "text": rec["text"],
        "emotion_id": emotion_id,
        "intent_id": intent_id,
        "state_id": state_id,
        "数据编号": i,
    })

if errors:
    print(f"  映射错误 {len(errors)} 条:")
    for idx, msg in errors[:10]:
        print(f"    [{idx}] {msg}")
    if len(errors) > 10:
        print(f"    ... 还有 {len(errors) - 10} 条")

print(f"  成功映射: {len(mapped)} / {len(records)}")

# ── 按 state_id 分层划分 8:1:1 ───────────────────────────────────────────
rng = random.Random(RANDOM_STATE)

# 按 state_id 分组
state_groups = defaultdict(list)
for rec in mapped:
    state_groups[rec["state_id"]].append(rec)

print(f"  state_id 种类: {len(state_groups)}")

# 每个组内打乱后按 8:1:1 划分
train, val, test = [], [], []
for sid in sorted(state_groups):
    group = state_groups[sid]
    rng.shuffle(group)
    n = len(group)
    n_train = round(n * 0.8)
    n_val = round(n * 0.1)
    # 剩余全部给 test
    train.extend(group[:n_train])
    val.extend(group[n_train:n_train + n_val])
    test.extend(group[n_train + n_val:])

# ── 写出 JSONL ─────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)

for split_name, split_data in [("train", train), ("val", val), ("test", test)]:
    out_path = os.path.join(OUTPUT_DIR, f"{split_name}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for rec in split_data:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  写入 {out_path}: {len(split_data)} 条")

# ── 统计与验证 ────────────────────────────────────────────────────────────
all_data = train + val + test
total = len(all_data)

print(f"\n{'='*60}")
print(f"数据集统计:")
print(f"训练集: {len(train)} 条")
print(f"验证集: {len(val)} 条")
print(f"测试集: {len(test)} 条")
print(f"总计: {total} 条")

# 意图分布
intent_counter = Counter(d["intent_id"] for d in all_data)
coarse_intent_names = {v: k for k, v in coarse_intent2id.items()}
print(f"\n意图分布:")
for iid in sorted(intent_counter):
    name = coarse_intent_names.get(iid, f"unknown({iid})")
    cnt = intent_counter[iid]
    if iid == 4:
        print(f"  {name}({iid}): 约{cnt}条")
    else:
        print(f"  {name}({iid}): {cnt}条")

# 情绪分布
emo_counter = Counter(d["emotion_id"] for d in all_data)
coarse_emo_names = {v: k for k, v in coarse_emotion2id.items()}
pos = emo_counter.get(0, 0)
neu = emo_counter.get(1, 0)
neg = emo_counter.get(2, 0)
print(f"\n情绪分布:")
print(f"  正面(0): {pos}条")
print(f"  中性(1): {neu}条")
print(f"  负面(2): {neg}条")

if pos > 0:
    ratio_neu = round(neu / pos, 1)
    ratio_neg = round(neg / pos, 1)
    print(f"  (比例 1:{ratio_neu}:{ratio_neg})")

# state_id 分布
state_counter = Counter(d["state_id"] for d in all_data)
print(f"\nstate_id 分布: {len(state_counter)} 种, 最少={min(state_counter.values())}, 最多={max(state_counter.values())}")

# ── 断言验证 ──────────────────────────────────────────────────────────────
assert 3500 <= total <= 3800, f"数据量异常: {total} 不在 [3500, 3800] 范围"
assert set(intent_counter.keys()) <= {0, 1, 2, 3, 4}, f"异常 intent_id: {set(intent_counter.keys())}"
assert set(emo_counter.keys()) <= {0, 1, 2}, f"异常 emotion_id: {set(emo_counter.keys())}"
assert intent_counter.get(4, 0) > 300, f"其它样本不足: {intent_counter.get(4, 0)}"
assert all(d["intent_id"] != -100 for d in all_data), "存在 -100 掩码"
assert pos >= 600, f"正面数量不足: {pos}"
assert neu >= 1000, f"中性数量不足: {neu}"
assert neg >= 1200, f"负面数量不足: {neg}"

train_ratio = len(train) / total
val_ratio = len(val) / total
test_ratio = len(test) / total
assert 0.78 < train_ratio < 0.82, f"训练集比例异常: {train_ratio:.3f}"
assert 0.08 < val_ratio < 0.12, f"验证集比例异常: {val_ratio:.3f}"
assert 0.08 < test_ratio < 0.12, f"测试集比例异常: {test_ratio:.3f}"

print(f"\n{'='*60}")
print(f"全部验证通过!")
print(f"\n[WARNING] 情绪不平衡版本 - 正面{pos}/中性{neu}/负面{neg} (1:{ratio_neu}:{ratio_neg})")
