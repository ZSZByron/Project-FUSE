"""
批量5轮DeepSeek标注 + 投票 + Reasoner复核 + 质量分层
对4582条文本执行5次DeepSeek-chat标注(温度微调)，majority vote确定标签，
低置信度样本用deepseek-reasoner复核，最终输出带quality标记的JSONL。
"""

import os
import sys
import asyncio
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

# 配置路径
SCRIPT_DIR = Path(__file__).parent.parent
DATA_DIR = SCRIPT_DIR / "data" / "deepseek_labeled"
CONFIGS_DIR = SCRIPT_DIR / "configs"
EVIDENCE_DIR = SCRIPT_DIR.parent / ".sisyphus" / "evidence"

# 确保输出目录存在
DATA_DIR.mkdir(parents=True, exist_ok=True)
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

# API配置
API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("ZHIPU_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
CHAT_MODEL = "deepseek-chat"
REASONER_MODEL = "deepseek-reasoner"

# 有效标签
VALID_LABELS = {
    '资讯-提问', '资讯-求证', '资讯-推测', '资讯-分享',
    '观点-赞扬', '观点-批评', '观点-指责', '观点-抱怨',
    '建议-建议', '建议-呼吁',
    '表达-吐槽', '表达-调侃', '表达-抒发'
}

# 5轮温度配置
TEMPERATURES = [0.1, 0.15, 0.2, 0.15, 0.1]

# 并发控制
MAX_CONCURRENT = 10
TEXT_MAX_LENGTH = 500
REQUEST_TIMEOUT = 60
MAX_RETRIES = 3

# 加载label_maps.json
def load_label_maps() -> Dict:
    with open(CONFIGS_DIR / "label_maps.json", "r", encoding="utf-8") as f:
        return json.load(f)


# 加载分类标准和few-shot (复用deepseek_label.py)
def build_system_prompt() -> str:
    """构建标注prompt，复用Task 1的分类标准和few-shot"""
    sys.path.insert(0, str(SCRIPT_DIR / "scripts"))
    from deepseek_label import CLASSIFICATION_STANDARD, load_few_shot_examples
    few_shot = load_few_shot_examples()

    return f"""你是一个专业的社交媒体文本标注助手。你的任务是对给定的中文微博文本进行意图分类。

{CLASSIFICATION_STANDARD}

{few_shot}

## 输出格式
你必须只输出一个JSON对象，包含以下字段：
- "label": 完整标签（如"观点-指责"、"资讯-提问"等，必须是13种有效标签之一）
- "confidence": 置信度（1-10的整数，10表示非常确定）
- "reasoning": 简短的分类理由（不超过50字）

示例输出：
{{"label": "观点-指责", "confidence": 9, "reasoning": "矛头指向具体责任方"}}

现在请分析以下微博文本的意图：
"""


async def call_deepseek_chat(
    client: AsyncOpenAI,
    system_prompt: str,
    text: str,
    temperature: float,
    semaphore: asyncio.Semaphore
) -> Dict:
    """单次DeepSeek-chat调用"""
    async with semaphore:
        truncated = text[:TEXT_MAX_LENGTH]
        for attempt in range(MAX_RETRIES):
            try:
                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=CHAT_MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": truncated}
                        ],
                        temperature=temperature,
                        max_tokens=200,
                        response_format={"type": "json_object"}
                    ),
                    timeout=REQUEST_TIMEOUT
                )

                content = response.choices[0].message.content
                if content is None:
                    raise ValueError("API返回空内容")

                result = json.loads(content)
                label = result.get("label", "")

                if label in VALID_LABELS:
                    confidence = result.get("confidence", 5)
                    reasoning = result.get("reasoning", "")
                    return {
                        "label": label,
                        "confidence": min(10, max(1, int(confidence))),
                        "reasoning": reasoning
                    }

                # 标签不合法，第一次重试增强prompt
                if attempt == 0:
                    retry_prompt = system_prompt + (
                        "\n\n## 严格提醒\n你必须从以下有效标签中选择:\n"
                        + ", ".join(sorted(VALID_LABELS))
                        + "\n只输出JSON，不要输出其他内容。"
                    )
                    response = await asyncio.wait_for(
                        client.chat.completions.create(
                            model=CHAT_MODEL,
                            messages=[
                                {"role": "system", "content": retry_prompt},
                                {"role": "user", "content": truncated}
                            ],
                            temperature=temperature,
                            max_tokens=200,
                            response_format={"type": "json_object"}
                        ),
                        timeout=REQUEST_TIMEOUT
                    )
                    content = response.choices[0].message.content
                    if content is not None:
                        retry_result = json.loads(content)
                        retry_label = retry_result.get("label", "")
                        if retry_label in VALID_LABELS:
                            return {
                                "label": retry_label,
                                "confidence": min(10, max(1, int(retry_result.get("confidence", 5)))),
                                "reasoning": retry_result.get("reasoning", "")
                            }

                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(1.5 ** attempt)

            except asyncio.TimeoutError:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(1.5 ** attempt)
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(1.5 ** attempt)

        # fallback
        return {
            "label": "表达-抒发",
            "confidence": 1,
            "reasoning": "API调用失败，使用fallback"
        }


async def call_deepseek_reasoner(
    client: AsyncOpenAI,
    system_prompt: str,
    text: str,
    semaphore: asyncio.Semaphore
) -> Dict:
    """单次DeepSeek-reasoner调用(temperature=0)"""
    async with semaphore:
        truncated = text[:TEXT_MAX_LENGTH]
        for attempt in range(MAX_RETRIES):
            try:
                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=REASONER_MODEL,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": truncated}
                        ],
                        temperature=0,
                        max_tokens=500,
                        response_format={"type": "json_object"}
                    ),
                    timeout=120  # reasoner需要更长时间
                )

                content = response.choices[0].message.content
                if content is None:
                    raise ValueError("Reasoner API返回空内容")

                result = json.loads(content)
                label = result.get("label", "")

                if label in VALID_LABELS:
                    confidence = result.get("confidence", 5)
                    reasoning = result.get("reasoning", "")
                    return {
                        "label": label,
                        "confidence": min(10, max(1, int(confidence))),
                        "reasoning": reasoning
                    }

                # 尝试从reasoning内容中提取标签
                reasoning_text = result.get("reasoning", "")
                fallback_conf = int(result.get("confidence", 5))
                for valid_label in VALID_LABELS:
                    if valid_label in reasoning_text:
                        return {
                            "label": valid_label,
                            "confidence": min(10, max(1, fallback_conf)),
                            "reasoning": reasoning_text
                        }

                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2.0 ** attempt)

            except asyncio.TimeoutError:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2.0 ** attempt)
            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(2.0 ** attempt)

        # fallback
        return {
            "label": "表达-抒发",
            "confidence": 1,
            "reasoning": "Reasoner调用失败，使用fallback"
        }


def compute_voting(pass_results: List[Dict]) -> Dict:
    """
    对5次标注结果进行majority vote
    Returns: {
        "fine_intent": str,
        "confidence": float (mean of 5 confidences),
        "consistency": float (max_count / 5),
        "vote_counts": Dict[str, int],
        "pass_results": List[Dict]  # 保留原始5次结果
    }
    """
    labels = [r["label"] for r in pass_results]
    confidences = [r["confidence"] for r in pass_results]
    counter = Counter(labels)

    most_common_label, max_count = counter.most_common(1)[0]
    mean_confidence = sum(confidences) / len(confidences)
    consistency = max_count / len(pass_results)

    return {
        "fine_intent": most_common_label,
        "confidence": round(mean_confidence, 2),
        "consistency": round(consistency, 2),
        "vote_counts": dict(counter),
        "pass_results": pass_results
    }


def assign_quality(voting_result: Dict, is_reasoner_reviewed: bool = False) -> str:
    """
    质量分层:
    - high: consistency >= 4/5 (0.8) AND confidence >= 7
    - medium: consistency >= 3/5 (0.6) AND confidence >= 5
    - reviewed: reasoner复核后的结果
    - low: 5次全不同(consistency = 0.2)
    """
    if is_reasoner_reviewed:
        return "reviewed"

    consistency = voting_result["consistency"]
    confidence = voting_result["confidence"]

    if consistency >= 0.8 and confidence >= 7:
        return "high"
    elif consistency >= 0.6 and confidence >= 5:
        return "medium"
    elif consistency <= 0.2:
        return "low"
    else:
        # 中间地带 (consistency 0.4, 或不满足high/medium条件)
        if consistency >= 0.6:
            return "medium"
        return "low"


def apply_label_mapping(fine_intent: str, label_maps: Dict) -> Dict:
    """通过label_maps.json映射: fine_intent -> coarse_intent -> intent_id -> state_id"""
    fine2coarse = label_maps.get("fine2coarse_intent", {})
    fine2id = label_maps.get("fine2coarse_intent_id", {})
    state_matrix = label_maps.get("state_matrix", {})

    coarse_intent = fine2coarse.get(fine_intent, "其它")
    intent_id = fine2id.get(fine_intent, -1)

    # state_id需要emotion信息，这里默认用中性
    # 后续Task 5/6会补充emotion映射
    state_key = f"{coarse_intent},中性"
    state_id = state_matrix.get(state_key, -1)

    return {
        "coarse_intent": coarse_intent,
        "intent_id": intent_id,
        "state_id": state_id
    }


# === Checkpoint helpers ===

CHECKPOINT_DIR = DATA_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)


def save_pass_checkpoint(pass_num: int, index: int, results: List[Dict]):
    """保存单轮标注checkpoint"""
    path = CHECKPOINT_DIR / f"pass_{pass_num}_checkpoint.json"
    data = {"pass": pass_num, "next_index": index, "results": results}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


def load_pass_checkpoint(pass_num: int) -> Tuple[int, List[Dict]]:
    """加载单轮标注checkpoint，返回(start_index, results)"""
    path = CHECKPOINT_DIR / f"pass_{pass_num}_checkpoint.json"
    if not path.exists():
        return 0, []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("next_index", 0), data.get("results", [])


def save_voting_checkpoint(voting_results: List[Dict]):
    """保存voting结果checkpoint"""
    path = CHECKPOINT_DIR / "voting_checkpoint.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(voting_results, f, ensure_ascii=False)


def load_voting_checkpoint() -> Optional[List[Dict]]:
    """加载voting结果checkpoint"""
    path = CHECKPOINT_DIR / "voting_checkpoint.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_reasoner_checkpoint(results: List[Dict]):
    """保存reasoner复核结果checkpoint"""
    path = CHECKPOINT_DIR / "reasoner_checkpoint.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)


def load_reasoner_checkpoint() -> Optional[List[Dict]]:
    """加载reasoner复核结果checkpoint"""
    path = CHECKPOINT_DIR / "reasoner_checkpoint.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# === Main pipeline ===

async def run_single_pass(
    text_items: List[Dict],
    pass_num: int,
    temperature: float,
    checkpoint_exists: bool = False
) -> List[Dict]:
    """执行单轮标注"""
    print(f"\n{'='*60}")
    print(f"PASS {pass_num}/5 | Temperature: {temperature} | Texts: {len(text_items)}")
    print(f"{'='*60}")

    # 检查checkpoint
    start_index, existing_results = load_pass_checkpoint(pass_num)
    if start_index > 0:
        print(f"[RESUME] Pass {pass_num}: 从第 {start_index} 条恢复 ({len(existing_results)} 已有)")
        if start_index >= len(text_items):
            print(f"[SKIP] Pass {pass_num} already complete")
            return existing_results[:len(text_items)]
    else:
        existing_results = []

    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    system_prompt = build_system_prompt()

    results = list(existing_results)
    batch_size = 100  # 每100条保存一次

    for batch_start in range(start_index, len(text_items), batch_size):
        batch_end = min(batch_start + batch_size, len(text_items))
        batch_texts = [item["text"] for item in text_items[batch_start:batch_end]]

        print(f"[Pass {pass_num}] Processing {batch_start}-{batch_end-1} ({len(batch_texts)} items)...")

        tasks = [
            call_deepseek_chat(client, system_prompt, text, temperature, semaphore)
            for text in batch_texts
        ]
        batch_results = await asyncio.gather(*tasks)
        results.extend(batch_results)

        # 保存checkpoint
        save_pass_checkpoint(pass_num, batch_end, results)
        print(f"[Pass {pass_num}] Checkpoint saved: {len(results)}/{len(text_items)}")

        # 简单统计
        label_dist = Counter(r["label"] for r in batch_results)
        print(f"[Pass {pass_num}] Batch label distribution: {dict(label_dist.most_common(5))}")

        # 小延迟避免rate limit
        await asyncio.sleep(0.5)

    print(f"[Pass {pass_num}] COMPLETE: {len(results)} results")
    return results[:len(text_items)]


async def run_all_passes(texts: List[Dict]) -> List[List[Dict]]:
    """执行全部5轮标注"""
    all_passes = []

    for pass_num in range(1, 6):
        temp = TEMPERATURES[pass_num - 1]
        pass_results = await run_single_pass(texts, pass_num, temp)
        all_passes.append(pass_results)

        # 每轮之间小延迟
        if pass_num < 5:
            await asyncio.sleep(2)

    return all_passes


def compute_all_voting(all_passes: List[List[Dict]], texts: List[Dict]) -> List[Dict]:
    """
    对所有样本执行majority voting
    texts: [{"text": ..., "source": ...}, ...]
    """
    voting_results = []

    # 检查voting checkpoint
    existing = load_voting_checkpoint()
    if existing and len(existing) == len(texts):
        print(f"[VOTING] Resumed from checkpoint: {len(existing)} results")
        return existing

    for i in range(len(texts)):
        pass_results = []
        for pass_data in all_passes:
            if i < len(pass_data):
                pass_results.append(pass_data[i])
            else:
                pass_results.append({"label": "表达-抒发", "confidence": 1, "reasoning": "missing"})

        vote = compute_voting(pass_results)
        vote["index"] = i
        vote["text"] = texts[i]["text"]
        vote["source"] = texts[i]["source"]
        voting_results.append(vote)

        if (i + 1) % 500 == 0:
            save_voting_checkpoint(voting_results)
            print(f"[VOTING] Processed {i+1}/{len(texts)}")

    save_voting_checkpoint(voting_results)
    print(f"[VOTING] COMPLETE: {len(voting_results)} results")
    return voting_results


async def run_reasoner_review(voting_results: List[Dict]) -> List[Dict]:
    """
    对consistency <= 2/5 (0.4)的样本用deepseek-reasoner复核
    """
    # 检查checkpoint
    existing = load_reasoner_checkpoint()
    if existing:
        # 检查是否所有低一致性样本都已复核
        low_consistency = [(i, v) for i, v in enumerate(voting_results) if v["consistency"] <= 0.4]
        reviewed_indices = {r["index"] for r in existing}
        remaining = [(i, v) for i, v in low_consistency if i not in reviewed_indices]
        if not remaining:
            print(f"[REASONER] All {len(low_consistency)} low-consistency already reviewed")
            return existing
        print(f"[REASONER] Resumed: {len(existing)} reviewed, {len(remaining)} remaining")
        reasoner_results = list(existing)
    else:
        low_consistency = [(i, v) for i, v in enumerate(voting_results) if v["consistency"] <= 0.4]
        reasoner_results = []
        remaining = low_consistency

    if not remaining:
        print("[REASONER] No low-consistency samples to review")
        return reasoner_results

    print(f"\n{'='*60}")
    print(f"REASONER REVIEW | Low-consistency samples: {len(remaining)}")
    print(f"{'='*60}")

    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    semaphore = asyncio.Semaphore(5)  # reasoner并发更低(更贵)
    system_prompt = build_system_prompt()

    batch_size = 50
    for batch_start in range(0, len(remaining), batch_size):
        batch_end = min(batch_start + batch_size, len(remaining))
        batch_items = remaining[batch_start:batch_end]

        print(f"[REASONER] Processing {batch_start}-{batch_end-1} ({len(batch_items)} items)...")

        tasks = []
        for idx, vote in batch_items:
            tasks.append(
                call_deepseek_reasoner(client, system_prompt, vote["text"], semaphore)
            )

        batch_results = await asyncio.gather(*tasks)

        for j, (idx, vote) in enumerate(batch_items):
            reasoner_result = batch_results[j]
            reasoner_results.append({
                "index": idx,
                "text": vote["text"],
                "source": vote["source"],
                "original_vote": vote["fine_intent"],
                "original_consistency": vote["consistency"],
                "fine_intent": reasoner_result["label"],
                "confidence": reasoner_result["confidence"],
                "reasoning": reasoner_result["reasoning"],
                "reasoner_reviewed": True
            })

        save_reasoner_checkpoint(reasoner_results)
        print(f"[REASONER] Checkpoint saved: {len(reasoner_results)} reviewed")

        await asyncio.sleep(1.0)

    print(f"[REASONER] COMPLETE: {len(reasoner_results)} samples reviewed")
    return reasoner_results


def assemble_final_output(
    texts: List[Dict],
    voting_results: List[Dict],
    reasoner_results: List[Dict],
    label_maps: Dict
) -> List[Dict]:
    """
    组装最终输出:
    - reasoner复核的用reasoner结果
    - 其他用voting结果
    - 添加quality标签
    - 添加label映射
    """
    # 建立reasoner结果索引
    reasoner_map = {}
    for r in reasoner_results:
        reasoner_map[r["index"]] = r

    final = []
    for i in range(len(texts)):
        vote = voting_results[i]
        is_reasoner = i in reasoner_map

        if is_reasoner:
            rr = reasoner_map[i]
            fine_intent = rr["fine_intent"]
            confidence = rr["confidence"]
            consistency = vote["consistency"]  # 保持原始一致性
            quality = assign_quality(vote, is_reasoner_reviewed=True)
            reasoner_reviewed = True
            reasoning = rr["reasoning"]
            original_vote = rr.get("original_vote", "")
        else:
            fine_intent = vote["fine_intent"]
            confidence = vote["confidence"]
            consistency = vote["consistency"]
            quality = assign_quality(vote, is_reasoner_reviewed=False)
            reasoner_reviewed = False
            reasoning = vote["pass_results"][0].get("reasoning", "") if vote.get("pass_results") else ""
            original_vote = ""

        # Label mapping
        mapping = apply_label_mapping(fine_intent, label_maps)

        record = {
            "text": texts[i]["text"],
            "source": texts[i]["source"],
            "fine_intent": fine_intent,
            "coarse_intent": mapping["coarse_intent"],
            "intent_id": mapping["intent_id"],
            "state_id": mapping["state_id"],
            "confidence": confidence,
            "consistency": consistency,
            "quality": quality,
            "reasoner_reviewed": reasoner_reviewed,
            "original_vote": original_vote if original_vote else fine_intent,
            "reasoning": reasoning
        }

        # 保留投票详情(用于后续分析)
        if vote.get("vote_counts"):
            record["vote_counts"] = vote["vote_counts"]

        final.append(record)

    return final


def save_final_output(records: List[Dict]):
    """保存最终输出到labeled_raw.jsonl"""
    output_path = DATA_DIR / "labeled_raw.jsonl"
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[OUTPUT] Saved {len(records)} records to {output_path}")


def generate_stats(records: List[Dict]) -> Dict:
    """生成统计信息"""
    quality_dist = Counter(r["quality"] for r in records)
    intent_dist = Counter(r["fine_intent"] for r in records)
    consistency_dist = Counter(
        f"{int(r['consistency']*5)}/5" for r in records
    )
    reasoner_count = sum(1 for r in records if r["reasoner_reviewed"])

    total = len(records)
    hmr = (
        quality_dist.get("high", 0) + quality_dist.get("medium", 0)
        + quality_dist.get("reviewed", 0)
    )
    hmr_ratio = hmr / total if total > 0 else 0

    stats = {
        "total": total,
        "quality_distribution": dict(quality_dist),
        "quality_high_medium_reviewed_ratio": round(hmr_ratio, 4),
        "intent_distribution": dict(intent_dist),
        "consistency_distribution": dict(consistency_dist),
        "reasoner_reviewed_count": reasoner_count,
        "reasoner_reviewed_ratio": round(reasoner_count / total, 4) if total > 0 else 0,
        "avg_confidence": round(sum(r["confidence"] for r in records) / total, 2) if total > 0 else 0
    }

    # 保存统计
    stats_path = DATA_DIR / "batch_label_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"[STATS] Saved to {stats_path}")

    return stats


async def main():
    """主流程"""
    print("=" * 60)
    print("BATCH LABEL: 5-pass DeepSeek + Voting + Reasoner Review")
    print("=" * 60)

    if not API_KEY:
        print("[ERROR] No API key found (DEEPSEEK_API_KEY or ZHIPU_API_KEY)")
        sys.exit(1)

    # 1. 加载数据
    raw_path = DATA_DIR / "raw_texts.jsonl"
    print(f"\n[LOAD] Reading {raw_path}...")
    texts = []
    with open(raw_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                texts.append(json.loads(line))
    print(f"[LOAD] {len(texts)} texts loaded")

    if len(texts) != 4582:
        print(f"[WARNING] Expected 4582 texts, got {len(texts)}")

    # 2. 5轮标注
    all_passes = await run_all_passes(texts)

    # 验证每轮结果数
    for i, pass_data in enumerate(all_passes):
        assert len(pass_data) == len(texts), f"Pass {i+1}: {len(pass_data)} != {len(texts)}"

    # 3. Majority voting
    voting_results = compute_all_voting(all_passes, texts)

    # 4. Reasoner复核低一致性样本
    reasoner_results = await run_reasoner_review(voting_results)

    # 5. 组装最终输出
    label_maps = load_label_maps()
    final_records = assemble_final_output(texts, voting_results, reasoner_results, label_maps)

    # 6. 保存输出
    save_final_output(final_records)

    # 7. 生成统计
    stats = generate_stats(final_records)

    # 打印摘要
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total: {stats['total']}")
    print(f"Quality distribution:")
    for q, c in sorted(stats["quality_distribution"].items()):
        print(f"  {q}: {c} ({c/stats['total']*100:.1f}%)")
    print(f"High+Medium+Reviewed: {stats['quality_high_medium_reviewed_ratio']*100:.1f}%")
    print(f"Reasoner reviewed: {stats['reasoner_reviewed_count']} ({stats['reasoner_reviewed_ratio']*100:.1f}%)")
    print(f"Avg confidence: {stats['avg_confidence']}")


if __name__ == "__main__":
    asyncio.run(main())
