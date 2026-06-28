#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
定向补标 5 个空槽位
"""
import sys
import io
import json
import asyncio
import os
import pandas as pd
from pathlib import Path
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

API_KEY = os.getenv("ZHIPU_API_KEY")
BASE_URL = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
MODEL = "glm-4-flash"

# 5 empty slots
EMPTY_SLOTS = [
    ("观点-指责", "sad",      2,  "投诉+负面"),
    ("资讯-推测", "happy",    3,  "咨询+正面"),
    ("资讯-分享", "angry",    5,  "咨询+负面"),
    ("资讯-推测", "angry",    5,  "咨询+负面"),
    ("表达-调侃", "sad",     14,  "其它+负面"),
]
TARGET_PER_SLOT = 5

FINE2SMP = {
    "happy": "happy", "angry": "angry", "sad": "sad",
    "fear": "fear", "neutral": "neutral", "surprise": "surprise",
}

INTENT_PROMPT = (
    "You are a social media text intent classifier. "
    "Only output JSON: {\"intent\": \"intent_name\", \"reasoning\": \"reason\"}\n"
    "Valid intents: 观点-指责, 观点-批评, 观点-抱怨, 观点-赞扬, "
    "建议-建议, 建议-呼吁, 资讯-分享, 资讯-推测, 资讯-求证, 资讯-提问, "
    "表达-抒发, 表达-吐槽, 表达-调侃"
)

# Load raw data
records = []
for txt_file in Path("data/raw").rglob("*train*.txt"):
    if "test" in txt_file.name or "eval" in txt_file.name:
        continue
    try:
        with open(txt_file, "r", encoding="utf-8") as f:
            data = json.loads(f.read().strip())
        if isinstance(data, list):
            for item in data:
                records.append({
                    "smp_id": item.get("id"),
                    "text": item.get("content", ""),
                    "smp_label": item.get("label", ""),
                })
    except Exception:
        pass
raw_df = pd.DataFrame(records)
raw_df = raw_df[raw_df["text"].str.strip() != ""]
print("Raw data: %d" % len(raw_df))

# Collect used texts for dedup
used_texts = set()
for f in Path("data/auto_labeled/new/merged").glob("*.csv"):
    df = pd.read_csv(f, encoding="utf-8-sig")
    used_texts.update(df["text"].dropna().tolist())
for jf in Path("data/processed").glob("*.jsonl"):
    with open(jf, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line.strip())
            used_texts.add(rec.get("text", ""))
print("Used texts: %d (dedup pool)" % len(used_texts))

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)


async def classify(text):
    try:
        r = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": INTENT_PROMPT},
                {"role": "user", "content": text[:500]},
            ],
            temperature=0.1,
            max_tokens=100,
            response_format={"type": "json_object"},
            timeout=30,
        )
        c = json.loads(r.choices[0].message.content)
        return c.get("intent", ""), c.get("reasoning", "")
    except Exception as e:
        return "", str(e)[:50]


# Keywords to pre-filter candidates per slot
SLOT_KEYWORDS = {
    "观点-指责": ["必须", "应该", "责任", "说法", "管管", "追究", "惩治", "到底", "到底", "垃圾", "骗子"],
    "资讯-推测": ["可能", "估计", "也许", "猜测", "我觉得", "说不定", "大概", "应该"],
    "资讯-分享": ["刚刚", "看到", "转发", "分享", "新闻", "报道", "官方", "通报"],
    "表达-调侃": ["哈哈", "笑死", "搞笑", "段子", "吃瓜", "有趣", "好玩"],
}


async def fill_slot(intent, emotion, state_id, state_name):
    smp_label = FINE2SMP.get(emotion)
    pool = raw_df[
        (raw_df["smp_label"] == smp_label) & (~raw_df["text"].isin(used_texts))
    ]
    print(
        "Slot [%s + %s] (%s): pool=%d" % (intent, emotion, state_name, len(pool))
    )

    # Keyword pre-filter
    kws = SLOT_KEYWORDS.get(intent, [])
    if kws:
        mask = pool["text"].apply(lambda t: any(kw in str(t) for kw in kws))
        before = len(pool)
        pool = pool[mask].copy()
        print("  Keyword filter: %d -> %d" % (before, len(pool)))

    if len(pool) == 0:
        print("  No candidates after filter!")
        return []

    # Take up to 100 candidates, create all tasks at once
    candidates = pool.head(100)
    tasks = []
    for _, row in candidates.iterrows():
        tasks.append(classify(str(row["text"])))

    # Run all concurrently
    results_raw = await asyncio.gather(*tasks)

    # Collect matches
    matched = []
    for (_, row), (llm_intent, reasoning) in zip(candidates.iterrows(), results_raw):
        if llm_intent == intent and len(matched) < TARGET_PER_SLOT:
            matched.append(
                {
                    "text": str(row["text"]),
                    "emotion": emotion,
                    "intent": intent,
                    "source": "llm_slot_fill",
                    "smp_id": int(row["smp_id"]),
                    "emo_conf": -1.0,
                    "int_conf": -1.0,
                    "reasoning": reasoning,
                    "state_id": state_id,
                }
            )
            used_texts.add(str(row["text"]))
            print(
                "  [+] %s + %s | %s"
                % (intent, emotion, str(row["text"])[:60])
            )

    print("  Matched: %d/%d" % (len(matched), TARGET_PER_SLOT))
    return matched


async def main():
    all_new = []
    for intent, emotion, sid, sname in EMPTY_SLOTS:
        results = await fill_slot(intent, emotion, sid, sname)
        all_new.extend(results)

    if all_new:
        out = pd.DataFrame(all_new)
        out_path = Path("data/auto_labeled/new/merged/slot_fill_supplement.csv")
        out.to_csv(out_path, index=False, encoding="utf-8-sig")
        print("\nSlot fill done: %d records -> %s" % (len(all_new), out_path))
    else:
        print("\nNo new data")


asyncio.run(main())
