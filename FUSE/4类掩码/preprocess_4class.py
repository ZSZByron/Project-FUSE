"""
preprocess_4class.py — 将 balanced_v6.jsonl 转换为 4类意图掩码方案训练数据
================================================================================
意图: 4类 (投诉=0, 咨询=1, 建议=2, 表扬=3) + 其它=-100 (掩码)
情绪: 3类 (正面=0, 中性=1, 负面=2)
状态: 5×3 矩阵 (15 states, state_id 0-14，始终计算，不掩码)

映射管道（两步文本映射，避免 fine2coarse_intent_id 中的 -100 陷阱）:
  意图: coarse_intent (优先) 或 fine_intent → fine2coarse_intent → coarse_intent2id
        若结果为 其它(4)，则 intent_id = -100 (掩码)
  情绪: coarse_emotion (优先) 或 emotion → fine2coarse_emotion → coarse_emotion2id
  状态: state_matrix[f"{coarse_intent_name},{coarse_emotion_name}"] (始终计算)

输出字段契约 (对齐 dataset.py):
  text, emotion_id, intent_id, state_id, 数据编号

划分: 按 state_id 分层 8:1:1, random_state=42, 稀有状态(n<5)全归训练集
================================================================================
"""

import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.stdout.reconfigure(encoding="utf-8")

# ── 路径配置 ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SOURCE_FILE = os.path.join(SCRIPT_DIR, "backup", "balanced_v6.jsonl")
LABEL_MAP_FILE = os.path.join(PROJECT_ROOT, "configs", "label_maps.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "data")
RANDOM_STATE = 42

# ── 加载映射表 ────────────────────────────────────────────────────────────
with open(LABEL_MAP_FILE, "r", encoding="utf-8") as f:
    label_maps = json.load(f)

fine2coarse_intent = label_maps["fine2coarse_intent"]     # 文本→文本
coarse_intent2id = label_maps["coarse_intent2id"]         # 文本→ID (其它=4)
fine2coarse_emotion = label_maps["fine2coarse_emotion"]   # 文本→文本
coarse_emotion2id = label_maps["coarse_emotion2id"]       # 文本→ID
state_matrix = label_maps["state_matrix"]

# ── 加载源数据 ────────────────────────────────────────────────────────────
print(f"加载源数据: {SOURCE_FILE}")
records = []
with open(SOURCE_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            records.append(json.loads(line))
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
    raw_intent_id = coarse_intent2id[coarse_intent_name]
    # 4类方案: 其它(4) → -100 (掩码)
    intent_id = -100 if raw_intent_id == 4 else raw_intent_id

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

    # ── state_id (始终计算，使用完整5类意图名称) ──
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

# 每个组内打乱后按 8:1:1 划分; 稀有状态(n<5)全归训练集
train, val, test = [], [], []
for sid in sorted(state_groups):
    group = state_groups[sid]
    rng.shuffle(group)
    n = len(group)
    if n < 5:
        # 稀有状态: 全部归训练集
        train.extend(group)
        print(f"  state_id={sid}: {n}条 (稀有, 全归训练集)")
    else:
        n_train = round(n * 0.8)
        n_val = round(n * 0.1)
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
print(f"数据集统计 (4类意图掩码方案):")
print(f"训练集: {len(train)} 条")
print(f"验证集: {len(val)} 条")
print(f"测试集: {len(test)} 条")
print(f"总计: {total} 条")

# 意图分布 (含掩码)
intent_counter = Counter(d["intent_id"] for d in all_data)
coarse_intent_names = {v: k for k, v in coarse_intent2id.items()}
coarse_intent_names[-100] = "其它(MASKED)"
print(f"\n意图分布:")
masked_count = intent_counter.get(-100, 0)
valid_intent_count = sum(v for k, v in intent_counter.items() if k != -100)
print(f"  有效4类样本: {valid_intent_count} 条")
print(f"  掩码(其它)样本: {masked_count} 条")
for iid in sorted(intent_counter):
    name = coarse_intent_names.get(iid, f"unknown({iid})")
    cnt = intent_counter[iid]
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
for sid in sorted(state_counter):
    print(f"  state_id={sid}: {state_counter[sid]}条")

# ── 断言验证 ──────────────────────────────────────────────────────────────
assert 3500 <= total <= 3800, f"数据量异常: {total} 不在 [3500, 3800] 范围"
assert set(intent_counter.keys()) <= {-100, 0, 1, 2, 3}, \
    f"异常 intent_id: {set(intent_counter.keys())}"
assert set(emo_counter.keys()) <= {0, 1, 2}, \
    f"异常 emotion_id: {set(emo_counter.keys())}"
assert set(state_counter.keys()) <= set(range(15)), \
    f"异常 state_id: {set(state_counter.keys())}"

# 掩码样本数量验证 (约465条)
assert 400 <= masked_count <= 530, \
    f"掩码样本数量异常: {masked_count} (预期约465)"
# 4类有效样本验证 (约3160条)
assert 3000 <= valid_intent_count <= 3300, \
    f"4类有效样本数量异常: {valid_intent_count} (预期约3160)"

train_ratio = len(train) / total
val_ratio = len(val) / total
test_ratio = len(test) / total
assert 0.78 < train_ratio < 0.82, f"训练集比例异常: {train_ratio:.3f}"
assert 0.08 < val_ratio < 0.12, f"验证集比例异常: {val_ratio:.3f}"
assert 0.08 < test_ratio < 0.12, f"测试集比例异常: {test_ratio:.3f}"

print(f"\n{'='*60}")
print(f"全部验证通过!")
print(f"\n[INFO] 4类意图掩码方案")
print(f"  有效4类: {valid_intent_count} 条 (参与意图+情绪联合训练)")
print(f"  掩码其它: {masked_count} 条 (仅参与情绪训练, 意图损失被忽略)")
print(f"  state_id: 15种状态 (含其它相关状态 12-14), 始终参与训练")
