"""
select_balanced_from_smp.py
从 SMP2020+SMP2017 不重复数据中，使用 DeepSeek 进行三维联合平衡挑选。

三维平衡目标：
  1. Fine Intent 维度：每类目标 >=150 条（当前最低17条，比值14.71:1）
  2. Emotion 维度：每类目标 >=200 条（当前最低134条，比值2.99:1）
  3. Joint (Intent x Emotion) 维度：消除零样本组合，稀疏单元格优先补充

策略：
  Phase 1: 收集已有 checkpoint 中 DeepSeek 标注的高置信度数据（零成本）
  Phase 2: 从 SMP 未标注数据中，针对仍稀缺的联合单元格，用 DeepSeek 进行 intent+emotion 双标注
  Phase 3: 按联合矩阵需求量进行定向配额挑选

参考: deepseek_emotion_label.py 的 API 调用方式、prompt 模板、并发控制
API: DeepSeek (OpenAI 兼容格式), DEEPSEEK_API_KEY 环境变量
"""

import os
import sys
import json
import re
import asyncio
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
from collections import Counter, defaultdict
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

# =============================================================================
# 路径配置
# =============================================================================

SCRIPT_DIR = Path(__file__).parent.parent  # FUSE 目录
DATA_DIR = SCRIPT_DIR / "data" / "deepseek_labeled"
SMP_DATA = SCRIPT_DIR / "data" / "processed" / "smp_labeled_with_fine.csv"
INTENT_CKPT_DIR = DATA_DIR / "intent_checkpoint"

BALANCED_V2 = DATA_DIR / "balanced_v2.jsonl"
LABELED_FULL = DATA_DIR / "labeled_with_emotion.jsonl"

OUTPUT_DIR = DATA_DIR
OUTPUT_SELECTED = OUTPUT_DIR / "smp_selected_for_balance.jsonl"
OUTPUT_DS_RESULTS = OUTPUT_DIR / "smp_deepseek_annotations.jsonl"
OUTPUT_CKPT = OUTPUT_DIR / "smp_select_checkpoint.json"
OUTPUT_REPORT = OUTPUT_DIR / "smp_select_report.json"

# =============================================================================
# API 配置 (与 deepseek_emotion_label.py 一致)
# =============================================================================

API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = "deepseek-chat"

MAX_CONCURRENT = 10
TEXT_MAX_LENGTH = 500
CHECKPOINT_INTERVAL = 50
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3

# =============================================================================
# 标签定义
# =============================================================================

VALID_EMOTIONS = {'angry', 'fear', 'happy', 'neutral', 'sad', 'surprise'}

VALID_INTENTS = {
    '资讯-分享', '资讯-提问', '资讯-求证', '资讯-推测',
    '观点-赞扬', '观点-抱怨', '观点-指责', '观点-批评',
    '建议-建议', '建议-呼吁',
    '表达-抒发', '表达-吐槽', '表达-调侃'
}

COARSE_TO_FINE = {
    '咨询': ['资讯-分享', '资讯-提问', '资讯-求证', '资讯-推测'],
    '投诉': ['观点-抱怨', '观点-指责', '观点-批评', '观点-赞扬'],
    '建议': ['建议-建议', '建议-呼吁'],
    '表扬': ['观点-赞扬'],
    '其它': ['表达-抒发', '表达-吐槽', '表达-调侃'],
}

FINE_TO_COARSE = {}
for coarse, fines in COARSE_TO_FINE.items():
    for f in fines:
        FINE_TO_COARSE[f] = coarse

# =============================================================================
# 平衡目标参数
# =============================================================================

TARGET_PER_INTENT = 150
TARGET_PER_EMOTION = 200
MIN_PER_CELL = 5
TARGET_PER_CELL = 10
CANDIDATE_MULTIPLIER = 3

# =============================================================================
# DeepSeek Prompt 模板
# =============================================================================

INTENT_EMOTION_PROMPT = """你是一个专业的社交媒体文本分析助手。你需要同时判断给定微博文本的【意图细类】和【情绪类别】。

## 意图细类标准 (13类)

### 资讯类 (咨询)
- 资讯-分享：分享新闻、信息、知识、链接，无明确提问或求证意图
- 资讯-提问：提出问题，寻求解答或帮助
- 资讯-求证：求证某事是否属实，寻求确认或辟谣
- 资讯-推测：对事件进行推测、预测、猜测

### 观点类 (投诉/表扬)
- 观点-赞扬：表达赞美、认可、支持、钦佩
- 观点-抱怨：表达不满、失望、抱怨（非愤怒）
- 观点-指责：强烈批评、谴责、追责，带有愤怒
- 观点-批评：理性分析指出问题、不足，带有评价性质

### 建议类 (建议)
- 建议-建议：提出具体建议、方案、改进意见
- 建议-呼吁：呼吁行动、号召、倡议，通常面向群体

### 表达类 (其它)
- 表达-抒发：抒发个人情感、心情、感悟（非吐槽非调侃）
- 表达-吐槽：以幽默/讽刺/夸张方式抱怨或调侃某事
- 表达-调侃：轻松幽默地开玩笑、玩梗、搞笑（非负面对象）

## 情绪类别标准 (6类)

- angry：愤怒、生气、不满（有明确攻击对象）
- fear：恐惧、担忧、焦虑（面对威胁或不确定）
- happy：开心、愉快、满足（正面情绪）
- neutral：中性、客观陈述（无明显情绪色彩）
- sad：悲伤、难过、失落（与损失/困境相关）
- surprise：惊讶、震惊、意外（对意料之外的反应）

## 关键判断规则

1. 意图判断基于文本的**主要交际目的**（分享？提问？批评？建议？）
2. 情绪判断基于文本的**情感色彩**（愤怒？悲伤？中性？）
3. 意图和情绪是**独立维度**：一条"观点-批评"的文本可以是 angry 也可以是 sad
4. "表达-吐槽" vs "观点-抱怨"：吐槽更幽默夸张，抱怨更直接不满
5. "观点-指责" vs "观点-批评"：指责更激烈有攻击性，批评更理性

## 候选范围

根据粗类预分类，该文本的意图候选范围为：{candidate_intents}
（但你可以选出范围外的类别，如果你认为粗类预分有误）

## 输出格式

只输出一个JSON对象：
{"intent": "意图细类", "emotion": "情绪类别", "confidence": 1-10的整数, "reasoning": "简短理由(不超过30字)"}

示例：
{"intent": "资讯-求证", "emotion": "neutral", "confidence": 8, "reasoning": "求证信息属实，语气客观中立"}
{"intent": "观点-批评", "emotion": "angry", "confidence": 9, "reasoning": "批评政策不足，带有愤怒情绪"}
"""


# =============================================================================
# 工具函数
# =============================================================================

def load_jsonl(filepath: Path) -> list:
    if not filepath.exists():
        return []
    records = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def save_jsonl(records: list, filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_json(obj, filepath: Path) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_used_texts() -> Set[str]:
    used = set()
    for path in [BALANCED_V2, LABELED_FULL]:
        records = load_jsonl(path)
        for r in records:
            used.add(r.get("text", "").strip())
    return used


def safe_json_load(content: str) -> Optional[dict]:
    """安全解析 JSON，支持处理单引号、尾随逗号、markdown代码块等非标准格式"""
    if content is None:
        return None
    
    # 去除 BOM 和前后空白
    if isinstance(content, bytes):
        content = content.decode('utf-8')
    content = content.strip()
    
    if not content:
        return None
    
    # 尝试从 markdown 代码块中提取 JSON
    import re
    # 匹配 ```json ... ``` 或 ``` ... ```
    json_block_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
    if json_block_match:
        content = json_block_match.group(1)
        print(f"  [DEBUG] 从 markdown 代码块提取 JSON")
    
    # 尝试提取 JSON 对象 (找到第一个 { ... })
    if not content.startswith('{'):
        obj_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content, re.DOTALL)
        if obj_match:
            content = obj_match.group(0)
            print(f"  [DEBUG] 从文本中提取 JSON 对象")
    
    # 尝试标准 JSON 解析
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass
    
    # 尝试修复常见问题
    # 0. 去除双花括号 (DeepSeek 有时会将 { 输出为 {{)
    fixed = content.replace("{{", "{").replace("}}", "}")
    # 1. 单引号转双引号
    fixed = fixed.replace("'", '"')
    # 2. 去除尾随逗号
    fixed = re.sub(r',(\s*[}\]])', r'\1', fixed)
    
    try:
        return json.loads(fixed)
    except json.JSONDecodeError as e:
        # 记录原始内容和修复后内容用于调试
        print(f"  [DEBUG] JSON 解析失败")
        print(f"  [DEBUG] 原始内容 (前200): {content[:200]}")
        print(f"  [DEBUG] 修复后 (前200): {fixed[:200]}")
        print(f"  [DEBUG] 错误: {e}")
        return None


# =============================================================================
# Phase 1: 收集已有 checkpoint 数据
# =============================================================================

def collect_checkpoint_data(used_texts: Set[str]) -> List[Dict]:
    print("\n" + "=" * 60)
    print("Phase 1: 收集已有 Checkpoint 数据")
    print("=" * 60)

    if not INTENT_CKPT_DIR.exists():
        print(f"  [WARN] Checkpoint 目录不存在: {INTENT_CKPT_DIR}")
        return []

    collected = []
    seen_texts = set()

    for ckpt_file in sorted(INTENT_CKPT_DIR.iterdir()):
        if not ckpt_file.name.endswith(".jsonl"):
            continue

        records = load_jsonl(ckpt_file)
        for r in records:
            if not r.get("annotated", False):
                continue
            if r.get("confidence", 0) < 0.7:
                continue

            text = r.get("text", "").strip()
            if not text:
                continue
            if text in used_texts or text in seen_texts:
                continue

            predicted = r.get("predicted_intent", "")
            if predicted not in VALID_INTENTS:
                continue

            emotion = r.get("smp_emotion", "")
            if emotion not in VALID_EMOTIONS:
                continue

            collected.append({
                "text": text,
                "fine_intent": predicted,
                "emotion": emotion,
                "confidence": r.get("confidence", 0.7),
                "source": "checkpoint",
            })
            seen_texts.add(text)

    print(f"  收集到 {len(collected)} 条高置信度 checkpoint 数据")

    intent_dist = Counter(r["fine_intent"] for r in collected)
    print(f"  Intent 分布:")
    for k, v in sorted(intent_dist.items(), key=lambda x: x[1]):
        print(f"    {k}: {v}")

    return collected


# =============================================================================
# 计算联合矩阵缺口
# =============================================================================

def compute_joint_deficit(current_records, checkpoint_records):
    combined = current_records + checkpoint_records
    joint = defaultdict(int)
    for r in combined:
        intent = r.get("fine_intent", "")
        emotion = r.get("emotion", "")
        if intent in VALID_INTENTS and emotion in VALID_EMOTIONS:
            joint[(intent, emotion)] += 1

    deficits = {}
    for intent in VALID_INTENTS:
        for emotion in VALID_EMOTIONS:
            current_count = joint.get((intent, emotion), 0)
            deficit = max(0, MIN_PER_CELL - current_count)
            if deficit > 0:
                deficits[(intent, emotion)] = deficit
    return deficits


def compute_marginal_deficit(current_records, checkpoint_records):
    combined = current_records + checkpoint_records
    intent_counts = Counter(
        r.get("fine_intent", "") for r in combined
        if r.get("fine_intent", "") in VALID_INTENTS
    )
    emotion_counts = Counter(
        r.get("emotion", "") for r in combined
        if r.get("emotion", "") in VALID_EMOTIONS
    )

    intent_deficit = {
        i: max(0, TARGET_PER_INTENT - intent_counts.get(i, 0))
        for i in VALID_INTENTS
        if TARGET_PER_INTENT - intent_counts.get(i, 0) > 0
    }
    emotion_deficit = {
        e: max(0, TARGET_PER_EMOTION - emotion_counts.get(e, 0))
        for e in VALID_EMOTIONS
        if TARGET_PER_EMOTION - emotion_counts.get(e, 0) > 0
    }
    return intent_deficit, emotion_deficit


# =============================================================================
# Phase 2: 从 SMP 未标注数据中采样候选
# =============================================================================

def sample_smp_candidates(deficits, intent_deficit, used_texts, already_sampled):
    import pandas as pd

    print("\n" + "=" * 60)
    print("Phase 2: 从 SMP 数据采样候选")
    print("=" * 60)

    if not SMP_DATA.exists():
        print(f"  [ERROR] SMP 数据文件不存在: {SMP_DATA}")
        return []

    df = pd.read_csv(SMP_DATA, encoding="utf-8")
    df = df[~df["text"].str.strip().isin(used_texts)]
    df = df[~df["text"].str.strip().isin(already_sampled)]

    candidates = []
    sampled_texts = set()

    total_deficit = sum(deficits.values())
    print(f"  联合矩阵总缺口: {total_deficit} 条 (涉及 {len(deficits)} 个单元格)")
    print(f"  边际 intent 缺口: {sum(intent_deficit.values())} 条")

    for (intent, emotion), deficit in sorted(deficits.items(), key=lambda x: x[1], reverse=True):
        sample_size = deficit * CANDIDATE_MULTIPLIER

        mask = (
            (df["fine_intent"] == intent) &
            (df["smp_emotion"] == emotion) &
            (df["text"].str.strip() != "")
        )
        pool = df[mask]

        if len(pool) == 0:
            mask_intent = (
                (df["fine_intent"] == intent) &
                (df["text"].str.strip() != "")
            )
            pool_intent = df[mask_intent]
            if len(pool_intent) > 0:
                pool = pool_intent.sample(
                    n=min(sample_size, len(pool_intent)), random_state=42
                )

        if len(pool) == 0:
            coarse = FINE_TO_COARSE.get(intent, "")
            if coarse:
                mask_coarse = (
                    (df["coarse_intent"] == coarse) &
                    (df["text"].str.strip() != "")
                )
                pool_coarse = df[mask_coarse]
                if len(pool_coarse) > 0:
                    pool = pool_coarse.sample(
                        n=min(sample_size, len(pool_coarse)), random_state=42
                    )

        if len(pool) == 0:
            print(f"    [SKIP] {intent} x {emotion}: SMP 无候选数据")
            continue

        actual_size = min(sample_size, len(pool))
        sampled = pool.sample(n=actual_size, random_state=42)

        added = 0
        for _, row in sampled.iterrows():
            text = row["text"].strip()
            if text in sampled_texts:
                continue
            candidates.append({
                "text": text,
                "candidate_intent": intent,
                "candidate_emotion": emotion,
                "smp_fine_intent": row.get("fine_intent", ""),
                "smp_emotion": row.get("smp_emotion", ""),
                "coarse_intent": row.get("coarse_intent", ""),
                "smp_source": row.get("source", "smp"),
            })
            sampled_texts.add(text)
            added += 1

        print(f"    {intent} x {emotion}: 缺口={deficit}, 采样={added}")

    print(f"\n  总采样候选: {len(candidates)} 条")

    seen = set()
    unique = []
    for c in candidates:
        if c["text"] not in seen:
            seen.add(c["text"])
            unique.append(c)

    if len(unique) < len(candidates):
        print(f"  去重后: {len(unique)} 条 (移除 {len(candidates) - len(unique)} 条重复)")

    return unique


# =============================================================================
# Phase 2: DeepSeek 双标注
# =============================================================================

async def classify_intent_emotion(text, candidate_intents, temperature=0.1):
    if not API_KEY:
        return {"intent": "unknown", "emotion": "unknown", "confidence": 0, "reasoning": "API Key 未设置"}

    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    candidates_str = "、".join(candidate_intents) if candidate_intents else "所有13类"
    system_prompt = INTENT_EMOTION_PROMPT.replace("{candidate_intents}", candidates_str)
    truncated = text[:TEXT_MAX_LENGTH]

    for attempt in range(MAX_RETRIES):
        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": truncated},
                    ],
                    temperature=temperature,
                    max_tokens=200,
                    response_format={"type": "json_object"},
                ),
                timeout=REQUEST_TIMEOUT,
            )

            content = response.choices[0].message.content
            if content is None:
                raise ValueError("API 返回空内容")

            result = safe_json_load(content)
            if result is None:
                raise ValueError("JSON 解析失败")
            intent = result.get("intent", "")
            emotion = result.get("emotion", "")

            if intent in VALID_INTENTS and emotion in VALID_EMOTIONS:
                confidence = result.get("confidence", 5)
                return {
                    "intent": intent,
                    "emotion": emotion,
                    "confidence": min(10, max(1, confidence)),
                    "reasoning": result.get("reasoning", ""),
                }

            if attempt == 0:
                retry_hint = (
                    f"\n\n## 严格提醒\n"
                    f"intent 必须是以下之一: {', '.join(sorted(VALID_INTENTS))}\n"
                    f"emotion 必须是以下之一: {', '.join(sorted(VALID_EMOTIONS))}\n"
                    f"只输出 JSON，不要输出其他内容。"
                )
                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt + retry_hint},
                            {"role": "user", "content": truncated},
                        ],
                        temperature=temperature,
                        max_tokens=200,
                        response_format={"type": "json_object"},
                    ),
                    timeout=REQUEST_TIMEOUT,
                )
                content = response.choices[0].message.content
                if content is not None:
                    retry_result = safe_json_load(content)
                    if retry_result is None:
                        continue  # 尝试下一个 attempt
                    r_intent = retry_result.get("intent", "")
                    r_emotion = retry_result.get("emotion", "")
                    if r_intent in VALID_INTENTS and r_emotion in VALID_EMOTIONS:
                        return {
                            "intent": r_intent,
                            "emotion": r_emotion,
                            "confidence": min(10, max(1, retry_result.get("confidence", 5))),
                            "reasoning": retry_result.get("reasoning", ""),
                        }

            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** attempt)

        except asyncio.TimeoutError:
            print(f"  [WARN] API 超时 (attempt {attempt+1}/{MAX_RETRIES})")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** attempt)

        except Exception as e:
            print(f"  [WARN] API 调用失败 (attempt {attempt+1}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** attempt)

    return {"intent": "unknown", "emotion": "unknown", "confidence": 0, "reasoning": "API 调用失败"}


async def batch_classify_candidates(candidates, checkpoint_path=None, temperature=0.1):
    if not API_KEY:
        print("[WARN] DEEPSEEK_API_KEY 未设置，全部返回 fallback")
        return [
            {**c, "ds_intent": "unknown", "ds_emotion": "unknown",
             "ds_confidence": 0, "ds_reasoning": "API Key 未设置"}
            for c in candidates
        ]

    results = []
    start_index = 0

    if checkpoint_path and Path(checkpoint_path).exists():
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
            results = saved.get("results", [])
            start_index = saved.get("next_index", 0)
            print(f"  [CHECKPOINT] 从 checkpoint 恢复，已标注 {start_index} 条")

    remaining = candidates[start_index:]
    if not remaining:
        print(f"  [INFO] 所有候选已标注完毕")
        return results

    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    async def classify_one(candidate, index):
        async with semaphore:
            text = candidate["text"]
            candidate_intents = COARSE_TO_FINE.get(
                candidate.get("coarse_intent", ""), list(VALID_INTENTS)
            )
            ds_result = await classify_intent_emotion(text, candidate_intents, temperature)
            return {
                **candidate,
                "ds_intent": ds_result["intent"],
                "ds_emotion": ds_result["emotion"],
                "ds_confidence": ds_result["confidence"],
                "ds_reasoning": ds_result["reasoning"],
                "_index": index,
            }

    tasks = [classify_one(c, start_index + i) for i, c in enumerate(remaining)]

    for i in range(0, len(tasks), CHECKPOINT_INTERVAL):
        batch = tasks[i:i + CHECKPOINT_INTERVAL]
        batch_results = await asyncio.gather(*batch)
        results.extend(batch_results)

        if checkpoint_path:
            checkpoint_data = {
                "results": results,
                "next_index": start_index + i + len(batch_results),
            }
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
            print(f"  [CHECKPOINT] 已保存 {len(results)} 条结果到 {checkpoint_path}")

    results.sort(key=lambda x: x.get("_index", 0))
    for r in results:
        r.pop("_index", None)

    return results


# =============================================================================
# Phase 3: 按联合矩阵配额挑选
# =============================================================================

def select_by_quota(checkpoint_records, ds_annotated, current_records):
    print("\n" + "=" * 60)
    print("Phase 3: 按联合矩阵配额挑选")
    print("=" * 60)

    combined_current = current_records + checkpoint_records
    joint = defaultdict(int)
    intent_total = defaultdict(int)
    emotion_total = defaultdict(int)

    for r in combined_current:
        intent = r.get("fine_intent", "")
        emotion = r.get("emotion", "")
        if intent in VALID_INTENTS and emotion in VALID_EMOTIONS:
            joint[(intent, emotion)] += 1
            intent_total[intent] += 1
            emotion_total[emotion] += 1

    ds_pool = [
        r for r in ds_annotated
        if r.get("ds_confidence", 0) >= 6
        and r.get("ds_intent", "") in VALID_INTENTS
        and r.get("ds_emotion", "") in VALID_EMOTIONS
    ]
    print(f"  DeepSeek 高置信度候选池: {len(ds_pool)} 条")

    ds_by_cell = defaultdict(list)
    for r in ds_pool:
        cell = (r["ds_intent"], r["ds_emotion"])
        ds_by_cell[cell].append(r)

    all_cells = []
    for intent in VALID_INTENTS:
        for emotion in VALID_EMOTIONS:
            current = joint.get((intent, emotion), 0)
            deficit = max(0, TARGET_PER_CELL - current)
            all_cells.append((deficit, intent, emotion, current))

    all_cells.sort(key=lambda x: x[0], reverse=True)

    selected = []
    selected_texts = set(r["text"].strip() for r in combined_current)

    for deficit, intent, emotion, current in all_cells:
        if deficit <= 0:
            continue

        candidates = ds_by_cell.get((intent, emotion), [])
        candidates = [c for c in candidates if c["text"].strip() not in selected_texts]

        if not candidates:
            continue

        candidates.sort(key=lambda x: x.get("ds_confidence", 0), reverse=True)
        pick_count = min(deficit, len(candidates))
        picked = candidates[:pick_count]

        for p in picked:
            record = {
                "text": p["text"],
                "fine_intent": p["ds_intent"],
                "emotion": p["ds_emotion"],
                "confidence": p["ds_confidence"] / 10.0,
                "ds_reasoning": p.get("ds_reasoning", ""),
                "source": "smp_deepseek",
                "emotion_source": "deepseek",
                "intent_source": "deepseek",
                "smp_original_intent": p.get("smp_fine_intent", ""),
                "smp_original_emotion": p.get("smp_emotion", ""),
            }
            selected.append(record)
            selected_texts.add(p["text"].strip())
            joint[(intent, emotion)] += 1
            intent_total[intent] += 1
            emotion_total[emotion] += 1

        print(f"    {intent} x {emotion}: 补充 {pick_count} 条 (从 {current} 到 {current + pick_count})")

    print(f"\n  Phase 3 总挑选: {len(selected)} 条")

    print(f"\n  === 补充后 Intent 边际分布 ===")
    for intent in sorted(VALID_INTENTS, key=lambda x: intent_total.get(x, 0)):
        print(f"    {intent}: {intent_total.get(intent, 0)}")

    print(f"\n  === 补充后 Emotion 边际分布 ===")
    for emotion in sorted(VALID_EMOTIONS, key=lambda x: emotion_total.get(x, 0)):
        print(f"    {emotion}: {emotion_total.get(emotion, 0)}")

    return selected


# =============================================================================
# 主流程
# =============================================================================

async def main():
    import argparse

    parser = argparse.ArgumentParser(description="从 SMP 数据中三维平衡挑选")
    parser.add_argument("--phase", type=str, default="all", choices=["all", "1", "2", "3"])
    parser.add_argument("--temperature", type=float, default=0.1)
    args = parser.parse_args()

    print("=" * 60)
    print("SMP 三维平衡挑选脚本")
    print("=" * 60)
    print(f"  API Key: {'已设置' if API_KEY else '未设置 (DEEPSEEK_API_KEY)'}")
    print(f"  平衡目标: Intent>={TARGET_PER_INTENT}, Emotion>={TARGET_PER_EMOTION}")
    print(f"  联合单元格: 最低{MIN_PER_CELL}, 目标{TARGET_PER_CELL}")

    print("\n[STEP 0] 加载当前数据...")
    current_records = load_jsonl(BALANCED_V2)
    print(f"  balanced_v2: {len(current_records)} 条")

    used_texts = get_used_texts()
    print(f"  已用文本集合: {len(used_texts)} 条")

    checkpoint_records = []
    if args.phase in ("all", "1"):
        checkpoint_records = collect_checkpoint_data(used_texts)

    print("\n[STEP 1] 计算联合矩阵缺口...")
    joint_deficits = compute_joint_deficit(current_records, checkpoint_records)
    intent_deficit, emotion_deficit = compute_marginal_deficit(current_records, checkpoint_records)

    print(f"  联合矩阵缺口: {len(joint_deficits)} 个单元格需要补充")
    for cell, deficit in sorted(joint_deficits.items(), key=lambda x: x[1], reverse=True)[:15]:
        print(f"    {cell[0]} x {cell[1]}: 缺口 {deficit}")

    print(f"\n  Intent 边际缺口:")
    for intent, deficit in sorted(intent_deficit.items(), key=lambda x: x[1], reverse=True):
        print(f"    {intent}: 缺口 {deficit}")

    print(f"\n  Emotion 边际缺口:")
    for emotion, deficit in sorted(emotion_deficit.items(), key=lambda x: x[1], reverse=True):
        print(f"    {emotion}: 缺口 {deficit}")

    if args.phase == "1":
        output = OUTPUT_DIR / "smp_checkpoint_data.jsonl"
        save_jsonl(checkpoint_records, output)
        print(f"\n[DONE] Phase 1 完成，checkpoint 数据保存到: {output}")
        return

    ds_annotated = []
    if args.phase in ("all", "2"):
        ds_results_path = OUTPUT_DS_RESULTS
        ckpt_path = str(OUTPUT_CKPT)

        if ds_results_path.exists() and args.phase != "2":
            print(f"\n[STEP 2] 加载已有 DeepSeek 标注结果: {ds_results_path}")
            ds_annotated = load_jsonl(ds_results_path)
            print(f"  已标注: {len(ds_annotated)} 条")
        else:
            print(f"\n[STEP 2] 从 SMP 数据采样候选...")
            already_sampled = set()
            candidates = sample_smp_candidates(joint_deficits, intent_deficit, used_texts, already_sampled)

            if candidates:
                print(f"\n[STEP 2.1] DeepSeek 批量标注 ({len(candidates)} 条)...")
                print(f"  预计 API 调用: {len(candidates)} 次")
                print(f"  预计耗时: ~{len(candidates) // MAX_CONCURRENT * 3} 秒 (并发={MAX_CONCURRENT}, 超时={REQUEST_TIMEOUT}s)")

                ds_annotated = await batch_classify_candidates(candidates, checkpoint_path=ckpt_path, temperature=args.temperature)

                save_jsonl(ds_annotated, ds_results_path)
                print(f"  标注结果保存到: {ds_results_path}")

                valid = [r for r in ds_annotated if r.get("ds_intent", "") in VALID_INTENTS and r.get("ds_emotion", "") in VALID_EMOTIONS]
                print(f"  有效标注: {len(valid)} / {len(ds_annotated)}")

                intent_match = sum(1 for r in ds_annotated if r.get("ds_intent") == r.get("candidate_intent"))
                match_rate = intent_match / max(1, len(ds_annotated)) * 100
                print(f"  与候选 intent 一致率: {intent_match}/{len(ds_annotated)} ({match_rate:.1f}%)")
            else:
                print("  无候选数据需要标注")

    if args.phase == "2":
        print(f"\n[DONE] Phase 2 完成")
        return

    if args.phase in ("all", "3"):
        if not ds_annotated and OUTPUT_DS_RESULTS.exists():
            print(f"\n[STEP 3] 加载 DeepSeek 标注结果...")
            ds_annotated = load_jsonl(OUTPUT_DS_RESULTS)

        print(f"\n[STEP 3] 按联合矩阵配额挑选...")
        selected = select_by_quota(checkpoint_records, ds_annotated, current_records)

        all_new = []
        for r in checkpoint_records:
            all_new.append({
                "text": r["text"],
                "fine_intent": r["fine_intent"],
                "emotion": r["emotion"],
                "confidence": r.get("confidence", 0.7),
                "source": "smp_checkpoint",
                "emotion_source": "smp",
                "intent_source": "deepseek",
            })
        all_new.extend(selected)

        seen = set()
        unique_new = []
        for r in all_new:
            t = r["text"].strip()
            if t not in seen and t not in used_texts:
                seen.add(t)
                unique_new.append(r)

        ckpt_count = len([r for r in unique_new if r["source"] == "smp_checkpoint"])
        ds_count = len([r for r in unique_new if r["source"] == "smp_deepseek"])
        print(f"\n  总新增数据: {len(unique_new)} 条")
        print(f"    - Checkpoint 数据: {ckpt_count}")
        print(f"    - DeepSeek 新标注: {ds_count}")

        save_jsonl(unique_new, OUTPUT_SELECTED)
        print(f"\n  挑选结果保存到: {OUTPUT_SELECTED}")

        report = generate_report(current_records, checkpoint_records, ds_annotated, unique_new)
        save_json(report, OUTPUT_REPORT)
        print(f"  统计报告保存到: {OUTPUT_REPORT}")

    print("\n" + "=" * 60)
    print("[DONE] 三维平衡挑选完成")
    print("=" * 60)
    print(f"\n下一步操作:")
    print(f"  1. 检查结果: {OUTPUT_SELECTED}")
    print(f"  2. 检查报告: {OUTPUT_REPORT}")
    print(f"  3. 将挑选数据合并到 balanced_v2.jsonl 后重新运行 balance_dataset.py")


def generate_report(current_records, checkpoint_records, ds_annotated, selected):
    combined = current_records + selected
    joint = defaultdict(int)
    intent_total = defaultdict(int)
    emotion_total = defaultdict(int)

    for r in combined:
        intent = r.get("fine_intent", "")
        emotion = r.get("emotion", "")
        if intent in VALID_INTENTS and emotion in VALID_EMOTIONS:
            joint[(intent, emotion)] += 1
            intent_total[intent] += 1
            emotion_total[emotion] += 1

    emotions = sorted(VALID_EMOTIONS)
    intents = sorted(VALID_INTENTS, key=lambda x: intent_total.get(x, 0))
    matrix = {}
    for intent in intents:
        matrix[intent] = {}
        for emotion in emotions:
            matrix[intent][emotion] = joint.get((intent, emotion), 0)

    return {
        "summary": {
            "current_balanced_v2": len(current_records),
            "checkpoint_collected": len(checkpoint_records),
            "deepseek_annotated": len(ds_annotated),
            "selected_new": len(selected),
            "combined_total": len(current_records) + len(selected),
        },
        "intent_distribution_after": dict(sorted(intent_total.items(), key=lambda x: x[1])),
        "emotion_distribution_after": dict(sorted(emotion_total.items(), key=lambda x: x[1])),
        "joint_matrix_after": matrix,
        "zero_cells_after": [
            {"intent": intent, "emotion": emotion}
            for intent in VALID_INTENTS
            for emotion in VALID_EMOTIONS
            if joint.get((intent, emotion), 0) == 0
        ],
        "config": {
            "target_per_intent": TARGET_PER_INTENT,
            "target_per_emotion": TARGET_PER_EMOTION,
            "min_per_cell": MIN_PER_CELL,
            "target_per_cell": TARGET_PER_CELL,
            "candidate_multiplier": CANDIDATE_MULTIPLIER,
        },
    }


if __name__ == "__main__":
    asyncio.run(main())
