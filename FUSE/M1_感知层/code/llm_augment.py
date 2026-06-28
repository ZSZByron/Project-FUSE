#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM 辅助数据增强脚本 — 为 5 个稀有 state 补充候选样本

核心思路：
  模型预测不出某些 state 组合（如"投诉+正面"=happy+观点-指责），
  因为模型学到的是"投诉=负面情绪"的偏见。
  
  本脚本绕过模型预测，直接从 SMP 原始数据按情绪标签筛选候选池，
  再用 LLM 判断意图，构造模型无法自动生成的稀有组合。

数据流：
  auto_labeled_candidates.csv (13,455条，含SMP情绪标签)
    ↓ 按 SMP 情绪标签分池
    ↓ 按目标 state 的情绪维度，只取对应池子
    ↓ LLM 判断意图（只判断意图，情绪用SMP标签）
    ↓ 输出候选 CSV 供人工审核

运行：python llm_augment.py
输出：data/auto_labeled/llm_augment_state{XX}_候选.csv（按state拆分）
      data/auto_labeled/llm_augment_全部候选.csv（合并）
"""

import os
import sys
import json
import asyncio
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

import pandas as pd
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# 路径配置
# ============================================================
PROJECT_ROOT = Path(__file__).parent
# SMP2020 原始数据（36,374条）：usual_train.txt + virus_train.txt
SMP_RAW_TRAIN_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "auto_labeled"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "auto_labeled" / "llm_augment_checkpoints"
LOG_DIR = PROJECT_ROOT / "logs"

# ============================================================
# API 配置（复用 label_intent.py 的智谱API）
# ============================================================
API_KEY = os.getenv("ZHIPU_API_KEY", "")
BASE_URL = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
MODEL = "glm-4-flash"

# ============================================================
# 5 个稀有 state 定义：目标state → 所需SMP情绪 → 所需意图
# ============================================================
RARE_STATES = {
    0: {
        "name": "投诉+正面",
        "smp_emotions": ["happy"],                    # 从happy池里挑
        "target_intents": ["观点-指责", "观点-批评", "观点-抱怨"],  # 需要LLM判断为这些意图
        "target_count": 30,                           # 目标候选数
    },
    1: {
        "name": "投诉+中性",
        "smp_emotions": ["neutral"],
        "target_intents": ["观点-指责", "观点-批评", "观点-抱怨"],
        "target_count": 30,
    },
    6: {
        "name": "建议+正面",
        "smp_emotions": ["happy"],
        "target_intents": ["建议-建议", "建议-呼吁"],
        "target_count": 30,
    },
    8: {
        "name": "建议+负面",
        "smp_emotions": ["angry", "sad", "fear"],
        "target_intents": ["建议-建议", "建议-呼吁"],
        "target_count": 30,
    },
    11: {
        "name": "表扬+负面",
        "smp_emotions": ["angry", "sad", "fear"],
        "target_intents": ["观点-赞扬"],
        "target_count": 30,
    },
}

# ============================================================
# LLM 分类标准（精简版，只关注意图判断）
# ============================================================
INTENT_SYSTEM_PROMPT = """你是一个专业的社交媒体文本标注助手。你的任务是对给定的中文微博文本进行意图分类。

## 分类标准 (4大类, 12小类)

### 1. 资讯
用户主要为了获取、确认或传播信息，情感倾向相对中立或处于观望。
**提问**: 不懂就问，寻求事实性答案。（例：这是什么？怎么办？）
**求证**: 核实信息真伪，表达怀疑。（例：真的假的？消息源可靠吗？）
**推测**: 基于线索进行猜测或推理。（例：我觉得背后有人指使。）
**分享**: 提供新闻、链接、情报供他人参考。（例：刚刚看到的官方通报。）

### 2. 观点
用户输出明确的主观评价，带有较强的情感色彩（褒贬），旨在表达是非判断。
**赞扬**: 表达满意、支持、喜爱。（例：干得漂亮，必须支持！）
**批评**: 指出具体事物、产品或现象的缺点。（例：这个功能太烂了。）
**指责**: 将矛头指向具体的责任人或机构。（例：监管部门必须给个说法！）
**抱怨**: 宣泄个人的负面情绪或生活困境。（例：生活太难了，累成狗。）

### 3. 建议
用户从情绪转向行动导向，旨在解决问题或推动改变。
**建议**: 提出具体的建设性改进措施。（例：建议增加几个窗口。）
**呼吁**: 请求他人或集体采取行动。（例：大家转起来，不能让热度下去！）

### 4. 表达
用户侧重于情绪宣泄或修辞表达，内容往往解构、反讽或纯粹的情绪化，非实质性辩论。
**吐槽**: 讽刺、挖苦、阴阳怪气式的发泄。（例：也就是欺负老实人呗。）
**调侃**: 玩笑、玩梗、看热闹的心态。（例：吃瓜群众表示看不懂。）
**抒发**: 或单纯的发泄情绪，或含义不明/复杂。

## 优先级判断规则
如果一句话包含多种意图，以最核心的那个意图为准。
- 如果既有抱怨又有建议，通常归类为【建议】（如果重点是办法）或【观点-抱怨】（如果重点是发泄）。
- 如果是在骂人顺带提了个建议，归为【观点-指责】。

## 反讽识别规则
注意识别反语。例如"干得漂亮（配图灾难现场）"应归为【表达-吐槽】或【观点-批评】，而不是【观点-赞扬】。

## 输出格式
你必须只输出一个JSON对象，包含以下字段：
- "intent": 完整意图标签（从以下13个中选择一个）
- "reasoning": 简短的分类理由（不超过30字）

可选意图列表：
观点-指责, 观点-批评, 观点-抱怨, 观点-赞扬,
建议-建议, 建议-呼吁,
资讯-分享, 资讯-推测, 资讯-求证, 资讯-提问,
表达-抒发, 表达-吐槽, 表达-调侃

示例输出：
{"intent": "观点-批评", "reasoning": "指出具体缺点，带有负面评价"}
"""

# ============================================================
# 有效意图标签集合
# ============================================================
VALID_INTENTS = {
    "观点-指责", "观点-批评", "观点-抱怨", "观点-赞扬",
    "建议-建议", "建议-呼吁",
    "资讯-分享", "资讯-推测", "资讯-求证", "资讯-提问",
    "表达-抒发", "表达-吐槽", "表达-调侃",
}

# ============================================================
# 关键词预筛（缩小 LLM 调用量）
# ============================================================
INTENT_KEYWORDS = {
    "观点-指责": ["必须", "应该", "给我", "责任", "说法", "管管", "政府", "部门", "官方",
                   "不作为", "追究", "惩治", "到底", "混蛋", "垃圾", "骗子"],
    "观点-批评": ["太差", "太烂", "不行", "不好", "糟糕", "差劲", "失败", "问题",
                   "缺陷", "不满", "不满", "不满", "不足", "落后", "低级"],
    "观点-抱怨": ["太难", "太累", "受不了", "烦", "无奈", "崩溃", "心累", "累",
                   "郁闷", "痛苦", "困难", "苦", "穷", "没钱", "压力"],
    "建议-建议": ["建议", "应该", "可以", "希望", "能", "最好", "不妨", "提倡"],
    "建议-呼吁": ["转起来", "扩散", "关注", "支持", "行动", "大家", "呼吁", "转发"],
    "观点-赞扬": ["谢谢", "感谢", "棒", "厉害", "好", "赞", "优秀", "感动",
                   "感恩", "致敬", "支持"],
}

# ============================================================
# 并发控制
# ============================================================
MAX_CONCURRENT = 8       # 最大并发请求数
TEXT_MAX_LENGTH = 500    # 文本最大长度
CHECKPOINT_INTERVAL = 20 # 每处理20条保存一次检查点
REQUEST_TIMEOUT = 30     # API请求超时时间（秒）
MAX_RETRIES = 3          # 单条文本最大重试次数
BATCH_SIZE = 100         # 每批创建的 task 数量（控制内存）


def setup_logging():
    """配置日志输出到文件和控制台"""
    LOG_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"llm_augment_{timestamp}.log"

    sys.stdout.reconfigure(encoding="utf-8")

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return log_file


def load_source_data() -> pd.DataFrame:
    """
    加载 SMP2020 原始训练数据（36,374条）
    从 usual_train.txt + virus_train.txt 读取
    格式: [{"id": int, "content": str, "label": str}, ...]
    """
    records = []

    # 查找 train 目录下的 txt 文件
    for txt_file in SMP_RAW_TRAIN_DIR.rglob("*.txt"):
        if "train" not in txt_file.name.lower():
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
                logging.info(f"  加载 {txt_file.name}: {len(data)} 条")
        except Exception as e:
            logging.warning(f"  跳过 {txt_file.name}: {e}")

    if not records:
        logging.error("未找到任何 SMP 训练数据！请确认 data/raw/ 目录下有 usual_train.txt 和 virus_train.txt")
        sys.exit(1)

    df = pd.DataFrame(records)
    # 去除空文本
    df = df[df["text"].str.strip() != ""]
    # 标准化情绪标签
    valid_emotions = {"happy", "angry", "sad", "fear", "surprise", "neutral"}
    df = df[df["smp_label"].isin(valid_emotions)]
    df["smp_id"] = df["smp_id"].astype(int)

    logging.info(f"已加载 {len(df)} 条 SMP 原始数据（36,374条全集）")
    logging.info(f"列: {list(df.columns)}")
    label_counts = df["smp_label"].value_counts()
    logging.info(f"SMP情绪分布:\n{label_counts.to_string()}")

    return df


def build_candidate_pools(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    按 SMP 情绪标签构建候选池
    
    返回: {"happy": DataFrame, "neutral": DataFrame, ...}
    """
    pools = {}
    for label in df["smp_label"].unique():
        pool_df = df[df["smp_label"] == label].copy()
        pools[label] = pool_df
        logging.info(f"  情绪池 [{label}]: {len(pool_df)} 条")
    return pools


def save_checkpoint(results: List[Dict], state_id: int, done_indices: List[int]):
    """保存断点续标检查点"""
    CHECKPOINT_DIR.mkdir(exist_ok=True, parents=True)
    ckpt_path = CHECKPOINT_DIR / f"state_{state_id}_checkpoint.json"
    ckpt_data = {
        "state_id": state_id,
        "timestamp": datetime.now().isoformat(),
        "results": results,
        "done_indices": done_indices,
    }
    with open(ckpt_path, "w", encoding="utf-8") as f:
        json.dump(ckpt_data, f, ensure_ascii=False, indent=2)


def load_checkpoint(state_id: int) -> Tuple[List[Dict], List[int]]:
    """加载断点续标检查点"""
    ckpt_path = CHECKPOINT_DIR / f"state_{state_id}_checkpoint.json"
    if not ckpt_path.exists():
        return [], []
    with open(ckpt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    logging.info(f"  加载检查点: 已完成 {len(data['done_indices'])} 条")
    return data["results"], data["done_indices"]


async def classify_intent_single(
    client: AsyncOpenAI,
    text: str,
    semaphore: asyncio.Semaphore,
    smp_id: int,
    smp_label: str,
) -> Dict:
    """
    用 LLM 判断单条文本的意图
    
    返回: {"smp_id": int, "text": str, "smp_label": str, "intent": str, "reasoning": str, "success": bool}
    """
    async with semaphore:
        truncated = text[:TEXT_MAX_LENGTH]
        result = {"smp_id": smp_id, "text": text, "smp_label": smp_label,
                   "intent": None, "reasoning": "", "success": False}

        for attempt in range(MAX_RETRIES):
            try:
                messages = [
                    {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": truncated},
                ]

                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=0.1,
                    max_tokens=200,
                    response_format={"type": "json_object"},
                    timeout=REQUEST_TIMEOUT,
                )

                content = response.choices[0].message.content
                if content is None:
                    raise ValueError("API 返回空内容")

                parsed = json.loads(content)
                intent = parsed.get("intent", "")
                reasoning = parsed.get("reasoning", "")

                # 标准化意图标签
                intent = intent.strip()
                if intent in VALID_INTENTS:
                    result.update({"intent": intent, "reasoning": reasoning, "success": True})
                    return result

                # 无效标签，重试一次
                if attempt == 0:
                    retry_messages = [
                        {
                            "role": "system",
                            "content": INTENT_SYSTEM_PROMPT
                            + "\n\n## 严格提醒\n你必须从以下13个意图中选择一个:\n"
                            + ", ".join(sorted(VALID_INTENTS))
                            + "\n只输出JSON，格式: {\"intent\": \"意图名\", \"reasoning\": \"理由\"}",
                        },
                        {"role": "user", "content": truncated},
                    ]
                    retry_response = await client.chat.completions.create(
                        model=MODEL,
                        messages=retry_messages,  # type: ignore[arg-type]
                        temperature=0.1,
                        max_tokens=200,
                        response_format={"type": "json_object"},
                        timeout=REQUEST_TIMEOUT,
                    )
                    retry_content = retry_response.choices[0].message.content
                    if retry_content:
                        retry_parsed = json.loads(retry_content)
                        retry_intent = retry_parsed.get("intent", "").strip()
                        if retry_intent in VALID_INTENTS:
                            result.update({
                                "intent": retry_intent,
                                "reasoning": retry_parsed.get("reasoning", ""),
                                "success": True,
                            })
                            return result

            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(1.5 ** attempt)
                else:
                    result["reasoning"] = f"API错误: {str(e)[:50]}"

        return result


async def process_state(
    client: AsyncOpenAI,
    state_id: int,
    state_config: Dict,
    pool_df: pd.DataFrame,
) -> List[Dict]:
    """
    处理单个稀有 state：
    1. 从候选池中排除已训练数据（避免重复）
    2. 用 LLM 判断意图
    3. 筛选出匹配目标意图的样本
    4. 达到 target_count 后停止
    """
    state_name = state_config["name"]
    target_intents = set(state_config["target_intents"])
    target_count = state_config["target_count"]

    logging.info(f"\n{'='*60}")
    logging.info(f"处理 State {state_id}: {state_name}")
    logging.info(f"  候选池: {len(pool_df)} 条")
    logging.info(f"  目标意图: {target_intents}")
    logging.info(f"  目标数量: {target_count}")
    logging.info(f"{'='*60}")

    # 加载检查点
    existing_results, done_smp_ids = load_checkpoint(state_id)

    # 如果已达到目标数量，跳过
    matched = [r for r in existing_results if r.get("llm_intent") in target_intents or r.get("intent") in target_intents]
    if len(matched) >= target_count:
        logging.info(f"  已有 {len(matched)} 条匹配候选，跳过")
        return existing_results

    # 排除已处理的样本
    remaining_df = pool_df[~pool_df["smp_id"].isin(done_smp_ids)].copy()
    # 也排除已在训练集中的样本（通过smp_id）
    train_jsonl = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
    if train_jsonl.exists():
        train_ids = set()
        with open(train_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line.strip())
                if "data_id" in record:
                    train_ids.add(str(record["data_id"]))
        if train_ids:
            before = len(remaining_df)
            remaining_df = remaining_df[~remaining_df["smp_id"].isin(train_ids)]
            logging.info(f"  排除训练集样本: {before} → {len(remaining_df)}")

    logging.info(f"  待处理: {len(remaining_df)} 条")

    # 关键词预筛：缩小 LLM 调用量
    target_intents_list = state_config["target_intents"]
    if target_intents_list and all(k in INTENT_KEYWORDS for k in target_intents_list):
        pre_keywords = set()
        for intent in target_intents_list:
            pre_keywords.update(INTENT_KEYWORDS.get(intent, []))
        if pre_keywords:
            mask = remaining_df["text"].apply(
                lambda t: any(kw in str(t) for kw in pre_keywords)
            )
            before = len(remaining_df)
            remaining_df = remaining_df[mask].copy()
            logging.info(f"  关键词预筛: {before} → {len(remaining_df)} (命中任一关键词)")

    remaining_rows = list(remaining_df.iterrows())
    total_remaining = len(remaining_rows)
    logging.info(f"  预筛后待处理: {total_remaining} 条, 批次大小: {BATCH_SIZE}")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    results = existing_results
    done_indices = set(int(x) for x in done_smp_ids)
    matched_count = len(matched)

    # 分批处理，每批 BATCH_SIZE 条，避免一次性创建过多 async task
    batch_num = 0
    for batch_start in range(0, total_remaining, BATCH_SIZE):
        if matched_count >= target_count:
            break

        batch_rows = remaining_rows[batch_start:batch_start + BATCH_SIZE]
        batch_num += 1
        logging.info(f"  批次 {batch_num}: 行 {batch_start}-{batch_start + len(batch_rows) - 1} "
                     f"(匹配: {matched_count}/{target_count})")

        # 只为当前批次创建 task
        tasks = []
        for _, row in batch_rows:
            smp_id = int(row["smp_id"])
            if smp_id in done_indices:
                continue
            text = str(row["text"])
            smp_label = str(row["smp_label"])
            tasks.append((smp_id, classify_intent_single(client, text, semaphore, smp_id, smp_label)))

        # 等待本批次全部完成
        for smp_id, task in tasks:
            r = await task
            done_indices.add(r["smp_id"])

            record = {
                "smp_id": r["smp_id"],
                "text": r["text"],
                "smp_emotion": r["smp_label"],
                "llm_intent": r["intent"],
                "llm_reasoning": r["reasoning"],
                "is_target": r["intent"] in target_intents,
            }
            results.append(record)

            if r["intent"] in target_intents:
                matched_count += 1
                logging.info(
                    f"  [{matched_count}/{target_count}] 匹配! "
                    f"smp_id={r['smp_id']} | {r['smp_label']} | {r['intent']} | "
                    f"{r['text'][:40]}..."
                )

        # 每批保存检查点
        save_checkpoint(results, state_id, list(done_indices))
        processed_total = len(results) - len(existing_results)
        logging.info(f"  批次 {batch_num} 完成 | 累计处理: {processed_total} | 匹配: {matched_count}/{target_count}")

    # 最终保存
    save_checkpoint(results, state_id, list(done_indices))
    logging.info(f"  完成! 共处理 {len(results) - len(existing_results)} 条, 匹配 {matched_count} 条")

    return results


def export_results(all_results: Dict[int, List[Dict]]):
    """
    导出结果为 CSV 文件：
    1. 每个state一个文件（只含匹配的候选）
    2. 合并文件（全部匹配候选）
    """
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    all_matched = []

    for state_id, results in all_results.items():
        state_name = RARE_STATES[state_id]["name"]
        target_intents = set(RARE_STATES[state_id]["target_intents"])

        # 只导出匹配的候选
        matched = [r for r in results if r.get("is_target", False)]
        if not matched:
            logging.warning(f"State {state_id} ({state_name}): 无匹配候选")
            continue

        df = pd.DataFrame(matched)
        output_path = OUTPUT_DIR / f"llm_augment_state{state_id:02d}_{state_name}_候选.csv"
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        logging.info(f"  导出: {output_path} ({len(matched)} 条)")
        all_matched.extend(matched)

    # 合并导出
    if all_matched:
        merged_path = OUTPUT_DIR / "llm_augment_全部候选.csv"
        merged_df = pd.DataFrame(all_matched)
        merged_df.to_csv(merged_path, index=False, encoding="utf-8-sig")
        logging.info(f"  合并导出: {merged_path} ({len(all_matched)} 条)")

    # 汇总统计
    logging.info(f"\n{'='*60}")
    logging.info("增强数据汇总")
    logging.info(f"{'='*60}")
    for state_id, results in all_results.items():
        state_name = RARE_STATES[state_id]["name"]
        target_intents = set(RARE_STATES[state_id]["target_intents"])
        matched = [r for r in results if r.get("is_target", False)]
        logging.info(f"  State {state_id:2d} {state_name}: {len(matched):3d} 条候选")


async def main():
    """主流程"""
    setup_logging()

    # 检查 API Key
    if not API_KEY:
        logging.error("ZHIPU_API_KEY 环境变量未设置！请先设置:")
        logging.error("  set ZHIPU_API_KEY=your_api_key_here")
        logging.error("或:")
        logging.error("  $env:ZHIPU_API_KEY='your_api_key_here'")
        sys.exit(1)

    # 加载数据
    df = load_source_data()
    pools = build_candidate_pools(df)

    # 初始化 LLM 客户端
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    logging.info(f"[OK] LLM 客户端已初始化: {MODEL}")

    # 按顺序处理每个稀有 state
    all_results = {}
    for state_id, config in RARE_STATES.items():
        smp_emotions = config["smp_emotions"]

        # 合并所需的情绪池
        pool_frames = []
        for emo in smp_emotions:
            if emo in pools:
                pool_frames.append(pools[emo])
            else:
                logging.warning(f"  情绪池 [{emo}] 不存在，跳过")

        if not pool_frames:
            logging.warning(f"State {state_id}: 无可用候选池，跳过")
            continue

        pool_df = pd.concat(pool_frames, ignore_index=True)
        logging.info(f"  合并池大小: {len(pool_df)} 条 (来源: {smp_emotions})")

        # 处理
        results = await process_state(client, state_id, config, pool_df)
        all_results[state_id] = results

        # state 间暂停，避免 API 限速
        if state_id != list(RARE_STATES.keys())[-1]:
            await asyncio.sleep(2)

    # 导出结果
    export_results(all_results)

    logging.info("\n完成! 候选 CSV 已输出到 data/auto_labeled/ 目录")
    logging.info("下一步：人工审核 llm_augment_全部候选.csv，确认后合并进训练集")


if __name__ == "__main__":
    asyncio.run(main())
