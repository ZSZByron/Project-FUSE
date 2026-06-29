#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LLM 定向筛选补充稀有 State 脚本 — Task 7

目标: 为 state_12 (其它,正面) 和 state_13 (其它,中性) 补充数据

核心思路:
  模型 4-class 意图头只能预测 咨询/投诉/建议/表扬，永远不预测 "其它"。
  因此 state_12 和 state_13 在 smp_labeled_raw.csv 中为空。
  
  本脚本从 SMP 原始数据中按目标情绪筛选候选，再用 LLM 判断意图是否属于"其它"
  （即不属于任何明确的 咨询/投诉/建议/表扬 分类），构造模型无法自动生成的稀有组合。

数据流:
  SMP 原始数据 (smp_clean.csv, 37,033条)
    ↓ 排除已在训练集中的数据
    ↓ 按 SMP 情绪标签分池 (happy→state_12候选, neutral→state_13候选)
    ↓ LLM 判断意图是否为 "其它" (不属于四大粗类)
    ↓ 输出 llm_supplements.csv

运行: python FUSE/M1_感知层/code/llm_supplement.py
输出: FUSE/M1_感知层/data/01_labeled/llm_supplements.csv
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
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
CHECKPOINT_DIR = PROJECT_ROOT / "data" / "processed" / "llm_supplement_checkpoints"
LOG_DIR = PROJECT_ROOT / "logs"

# ============================================================
# API 配置（复用 llm_augment.py 的智谱API）
# ============================================================
API_KEY = os.getenv("ZHIPU_API_KEY", "")
BASE_URL = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
MODEL = "glm-4-flash"

# ============================================================
# 并发与批处理控制
# ============================================================
MAX_CONCURRENT = 8
TEXT_MAX_LENGTH = 500
CHECKPOINT_INTERVAL = 20
REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_DELAY = 5
BATCH_SIZE = 20
MAX_TOTAL_SUPPLEMENTS = 2000

# ============================================================
# 粗类映射：细意图 → 粗类
# ============================================================
COARSE_INTENT_MAP = {
    "观点-指责": "投诉", "观点-批评": "投诉", "观点-抱怨": "投诉", "观点-赞扬": "表扬",
    "建议-建议": "建议", "建议-呼吁": "建议",
    "资讯-分享": "咨询", "资讯-推测": "咨询", "资讯-求证": "咨询", "资讯-提问": "咨询",
    "表达-抒发": "其它", "表达-吐槽": "其它", "表达-调侃": "其它",
}

# ============================================================
# 情绪 → 粗情绪 映射
# ============================================================
COARSE_EMOTION_MAP = {
    "happy": "正面",
    "angry": "负面",
    "sad": "负面",
    "fear": "负面",
    "surprise": "负面",
    "neutral": "中性",
}

# ============================================================
# State 定义
# ============================================================
TARGET_STATES = {
    12: {
        "name": "其它,正面",
        "gap": 226,
        "target_emotion": "happy",       # SMP情绪标签
        "coarse_emotion": "正面",
        "coarse_intent": "其它",
        "description": "从happy情绪池中筛选意图不属于四大类的样本",
    },
    13: {
        "name": "其它,中性",
        "gap": 308,
        "target_emotion": "neutral",
        "coarse_emotion": "中性",
        "coarse_intent": "其它",
        "description": "从neutral情绪池中筛选意图不属于四大类的样本",
    },
}

# ============================================================
# LLM 分类标准（扩展版：增加"其它"判断）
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

VALID_INTENTS = {
    "观点-指责", "观点-批评", "观点-抱怨", "观点-赞扬",
    "建议-建议", "建议-呼吁",
    "资讯-分享", "资讯-推测", "资讯-求证", "资讯-提问",
    "表达-抒发", "表达-吐槽", "表达-调侃",
}


def setup_logging():
    """配置日志输出到文件和控制台"""
    LOG_DIR.mkdir(exist_ok=True, parents=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"llm_supplement_{timestamp}.log"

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


def load_gap_analysis() -> Dict:
    """加载 gap_analysis.json"""
    gap_path = DATA_DIR / "gap_analysis.json"
    with open(gap_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_unlabeled_pool() -> pd.DataFrame:
    """
    加载SMP候选数据池。
    
    使用 smp_clean.csv 作为源数据。
    这些数据已被模型预测并分配到 states 0-11，但 LLM 重新判断后
    如果意图属于"表达"类（→粗类"其它"），则可用于补充 state_12/13。
    
    排除逻辑：
    - 排除已在 train.jsonl / train_augmented.jsonl 中的文本
    - 不排除 smp_labeled_raw.csv（因为所有SMP数据都在其中，
      但它们被分配到了错误的state，这正是LLM要修正的）
    """
    clean_path = DATA_DIR / "smp_clean.csv"
    if not clean_path.exists():
        logging.error(f"未找到 {clean_path}")
        sys.exit(1)
    
    df = pd.read_csv(clean_path, encoding="utf-8")
    logging.info(f"已加载 smp_clean.csv: {len(df)} 条")
    logging.info(f"列: {list(df.columns)}")
    
    return df


def build_candidate_pool(
    df: pd.DataFrame,
    target_emotion: str,
    train_texts: set,
    max_candidates: int = 5000,
) -> pd.DataFrame:
    """
    从SMP数据中构建候选池:
    1. 按目标情绪筛选
    2. 排除已在原始训练集(train.jsonl + train_augmented.jsonl)中的数据
    3. 限制最大候选数
    """
    # 按目标情绪筛选
    candidates = df[df["smp_emotion"] == target_emotion].copy()
    logging.info(f"  情绪 [{target_emotion}] 池: {len(candidates)} 条")
    
    # 排除已在原始训练集中的数据（避免与已有训练数据重复）
    if train_texts:
        before = len(candidates)
        candidates = candidates[~candidates["text"].isin(train_texts)]
        if before > len(candidates):
            logging.info(f"  排除训练集文本: {before} → {len(candidates)}")
    
    # 限制候选池大小
    if len(candidates) > max_candidates:
        candidates = candidates.sample(n=max_candidates, random_state=42)
        logging.info(f"  随机采样: {len(candidates)} 条 (上限 {max_candidates})")
    
    logging.info(f"  最终候选池: {len(candidates)} 条")
    return candidates


def save_checkpoint(results: List[Dict], state_id: int, done_indices: List[str]):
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


def load_checkpoint(state_id: int) -> Tuple[List[Dict], List[str]]:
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
    smp_id: str,
    smp_emotion: str,
) -> Dict:
    """
    用 LLM 判断单条文本的意图
    
    返回: {"smp_id": str, "text": str, "smp_emotion": str,
            "intent": str, "coarse_intent": str, "coarse_emotion": str,
            "state_id": int, "reasoning": str, "success": bool, "is_target": bool}
    """
    async with semaphore:
        truncated = text[:TEXT_MAX_LENGTH]
        coarse_emotion = COARSE_EMOTION_MAP.get(smp_emotion, "中性")
        
        result = {
            "smp_id": smp_id,
            "text": text,
            "smp_emotion": smp_emotion,
            "emotion": smp_emotion,  # 输出列
            "intent": None,
            "coarse_intent": None,
            "coarse_emotion": coarse_emotion,
            "state_id": -1,
            "reasoning": "",
            "success": False,
            "is_target": False,
        }

        for attempt in range(MAX_RETRIES):
            try:
                messages = [
                    {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                    {"role": "user", "content": truncated},
                ]

                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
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
                    coarse_intent = COARSE_INTENT_MAP.get(intent, "其它")
                    
                    # 计算 state_id
                    emotion_to_idx = {"正面": 0, "中性": 1, "负面": 2}
                    intent_to_idx = {"咨询": 0, "投诉": 1, "建议": 2, "表扬": 3, "其它": 4}
                    emo_idx = emotion_to_idx.get(coarse_emotion, 1)
                    int_idx = intent_to_idx.get(coarse_intent, 4)
                    state_id = int_idx * 3 + emo_idx
                    
                    result.update({
                        "intent": intent,
                        "coarse_intent": coarse_intent,
                        "state_id": state_id,
                        "reasoning": reasoning,
                        "success": True,
                        "is_target": coarse_intent == "其它",
                    })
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
                        messages=retry_messages,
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
                            coarse_intent = COARSE_INTENT_MAP.get(retry_intent, "其它")
                            emo_idx = emotion_to_idx.get(coarse_emotion, 1)
                            int_idx = intent_to_idx.get(coarse_intent, 4)
                            state_id = int_idx * 3 + emo_idx
                            
                            result.update({
                                "intent": retry_intent,
                                "coarse_intent": coarse_intent,
                                "state_id": state_id,
                                "reasoning": retry_parsed.get("reasoning", ""),
                                "success": True,
                                "is_target": coarse_intent == "其它",
                            })
                            return result

            except Exception as e:
                if attempt < MAX_RETRIES - 1:
                    await asyncio.sleep(RETRY_DELAY)
                else:
                    result["reasoning"] = f"API错误: {str(e)[:50]}"

        return result


async def process_state(
    client: AsyncOpenAI,
    state_id: int,
    state_config: Dict,
    pool_df: pd.DataFrame,
    total_budget: int,
    global_count: Dict,
) -> List[Dict]:
    """
    处理单个目标 state：
    1. 从候选池中用 LLM 判断意图
    2. 筛选意图属于"其它"粗类的样本（表达-吐槽/抒发/调侃）
    3. 达到 gap 数量或预算用尽后停止
    """
    state_name = state_config["name"]
    target_count = state_config["gap"]
    coarse_target = state_config["coarse_intent"]

    logging.info(f"\n{'='*60}")
    logging.info(f"处理 State {state_id}: {state_name}")
    logging.info(f"  候选池: {len(pool_df)} 条")
    logging.info(f"  目标粗类: {coarse_target}")
    logging.info(f"  目标数量: {target_count}")
    logging.info(f"  全局预算: {global_count['used']}/{total_budget}")
    logging.info(f"{'='*60}")

    # 加载检查点
    existing_results, done_smp_ids = load_checkpoint(state_id)

    # 统计已有匹配数
    matched = [r for r in existing_results if r.get("is_target", False)]
    matched_count = len(matched)

    if matched_count >= target_count:
        logging.info(f"  已有 {matched_count} 条匹配，达到目标，跳过")
        return existing_results

    # 检查全局预算
    if global_count["used"] >= total_budget:
        logging.info(f"  全局预算已用尽 ({global_count['used']}/{total_budget})，跳过")
        return existing_results

    # 排除已处理样本
    remaining_df = pool_df[~pool_df["smp_id"].isin(done_smp_ids)].copy()
    logging.info(f"  待处理: {len(remaining_df)} 条")

    remaining_rows = list(remaining_df.iterrows())
    total_remaining = len(remaining_rows)

    semaphore = asyncio.Semaphore(MAX_CONCURRENT)

    results = list(existing_results)
    done_set = set(done_smp_ids)
    processed_in_session = 0
    checkpoint_counter = 0

    # 分批处理
    batch_num = 0
    for batch_start in range(0, total_remaining, BATCH_SIZE):
        # 检查是否已达目标
        if matched_count >= target_count:
            logging.info(f"  State {state_id}: 达到目标 {matched_count}/{target_count}，停止")
            break

        # 检查全局预算
        if global_count["used"] >= total_budget:
            logging.info(f"  全局预算已用尽 ({global_count['used']}/{total_budget})，停止")
            break

        batch_rows = remaining_rows[batch_start:batch_start + BATCH_SIZE]
        batch_num += 1
        logging.info(
            f"  批次 {batch_num}: 行 {batch_start}-{batch_start + len(batch_rows) - 1} "
            f"(匹配: {matched_count}/{target_count}, 预算: {global_count['used']}/{total_budget})"
        )

        # 创建当前批次的 async tasks
        tasks = []
        for _, row in batch_rows:
            smp_id = str(row["smp_id"])
            if smp_id in done_set:
                continue
            text = str(row["text"])
            smp_emotion = str(row["smp_emotion"])
            tasks.append((smp_id, classify_intent_single(
                client, text, semaphore, smp_id, smp_emotion
            )))

        # 等待本批次全部完成
        for smp_id, task in tasks:
            r = await task
            done_set.add(r["smp_id"])

            # 构建输出记录（保留smp_id用于checkpoint去重）
            record = {
                "text": r["text"],
                "emotion": r["smp_emotion"],
                "intent": r["intent"],
                "coarse_intent": r["coarse_intent"],
                "coarse_emotion": r["coarse_emotion"],
                "state_id": r["state_id"],
                "source": "llm_supplement",
                "llm_reasoning": r["reasoning"],
                "_smp_id": r["smp_id"],  # 内部字段，用于checkpoint去重
            }
            results.append(record)
            processed_in_session += 1
            checkpoint_counter += 1

            if r["is_target"]:
                matched_count += 1
                global_count["used"] += 1
                logging.info(
                    f"  [{matched_count}/{target_count}] 匹配! "
                    f"smp_id={r['smp_id']} | {r['smp_emotion']} | {r['intent']}→{r['coarse_intent']} | "
                    f"{r['text'][:40]}..."
                )

        # 每批保存检查点
        save_checkpoint(results, state_id, list(done_set))
        logging.info(
            f"  批次 {batch_num} 完成 | 本批处理: {processed_in_session} | "
            f"匹配: {matched_count}/{target_count} | 预算: {global_count['used']}/{total_budget}"
        )

    # 最终保存
    save_checkpoint(results, state_id, list(done_set))
    logging.info(
        f"  State {state_id} 完成! 处理 {processed_in_session} 条, 匹配 {matched_count} 条"
    )

    return results


def export_results(
    all_results: Dict[int, List[Dict]],
    target_states: Dict,
):
    """导出合并结果为 CSV"""
    OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
    all_records = []
    stats = {}

    for state_id, results in all_results.items():
        config = target_states[state_id]
        matched = [r for r in results if r.get("state_id") == state_id and r.get("coarse_intent") == "其它"]
        
        # 也包含所有结果记录（方便审查）
        for r in results:
            # 确保 source 字段存在
            if "source" not in r:
                r["source"] = "llm_supplement"
            all_records.append(r)

        stats[state_id] = {
            "name": config["name"],
            "gap": config["gap"],
            "total_processed": len(results),
            "matched": len(matched),
            "match_rate": f"{len(matched)/max(len(results),1)*100:.1f}%",
        }

    # 导出
    output_path = OUTPUT_DIR / "llm_supplements.csv"
    df = pd.DataFrame(all_records)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    logging.info(f"\n导出: {output_path} ({len(all_records)} 条)")

    # 汇总统计
    logging.info(f"\n{'='*60}")
    logging.info("LLM 补充数据汇总")
    logging.info(f"{'='*60}")
    total_matched = 0
    total_processed = 0
    for sid, s in stats.items():
        logging.info(
            f"  State {sid:2d} ({s['name']}): "
            f"处理 {s['total_processed']:4d} 条 | 匹配 {s['matched']:3d}/{s['gap']} | "
            f"命中率 {s['match_rate']}"
        )
        total_matched += s["matched"]
        total_processed += s["total_processed"]

    logging.info(f"{'-'*60}")
    logging.info(f"  合计: 处理 {total_processed} 条, 匹配 {total_matched} 条 (预算 ≤{MAX_TOTAL_SUPPLEMENTS})")
    
    # 按state分布统计
    if not df.empty:
        logging.info(f"\n输出列: {list(df.columns)}")
        logging.info(f"\nState分布:")
        state_dist = df[df['state_id'].isin([12, 13])].groupby('state_id').size()
        for sid, cnt in state_dist.items():
            logging.info(f"  state_{sid}: {cnt} 条")


async def main():
    """主流程"""
    setup_logging()

    # 检查 API Key
    if not API_KEY:
        logging.error("ZHIPU_API_KEY 环境变量未设置！")
        sys.exit(1)

    # 1. 加载缺口分析
    gap_data = load_gap_analysis()
    logging.info("已加载 gap_analysis.json")
    for state_key, state_info in gap_data["gap_analysis"].items():
        if state_info["gap"] > 0:
            logging.info(f"  {state_key}: 缺口 {state_info['gap']} 条 "
                        f"({state_info['coarse_intent']},{state_info['coarse_emotion']})")

    # 2. 加载SMP数据
    smp_df = load_unlabeled_pool()

    # 3. 加载已有训练集文本，用于排除重复
    train_texts = set()
    for train_file in ["train.jsonl", "train_augmented.jsonl"]:
        train_path = DATA_DIR / train_file
        if train_path.exists():
            with open(train_path, "r", encoding="utf-8") as f:
                for line in f:
                    record = json.loads(line.strip())
                    train_texts.add(record.get("text", ""))
            logging.info(f"已加载 {train_file} 文本用于排除")
    logging.info(f"训练集去重文本池: {len(train_texts)} 条")

    # 4. 初始化 LLM 客户端
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    logging.info(f"[OK] LLM 客户端已初始化: {MODEL}")

    # 5. 按顺序处理每个目标 state
    all_results = {}
    global_count = {"used": 0}  # 全局补充计数

    for state_id, config in TARGET_STATES.items():
        # 构建候选池
        pool_df = build_candidate_pool(
            smp_df,
            target_emotion=config["target_emotion"],
            train_texts=train_texts,
            max_candidates=3000,
        )

        if pool_df.empty:
            logging.warning(f"State {state_id}: 候选池为空，跳过")
            continue

        # 处理
        results = await process_state(
            client, state_id, config, pool_df,
            total_budget=MAX_TOTAL_SUPPLEMENTS,
            global_count=global_count,
        )
        all_results[state_id] = results

        # state 间暂停，避免 API 限速
        if state_id != list(TARGET_STATES.keys())[-1]:
            await asyncio.sleep(2)

    # 6. 导出结果
    export_results(all_results, TARGET_STATES)

    logging.info("\n完成! 补充数据已输出到 data/processed/llm_supplements.csv")


if __name__ == "__main__":
    asyncio.run(main())
