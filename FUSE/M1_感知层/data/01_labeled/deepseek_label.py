"""
DeepSeek文本意图分类标注脚本
使用 DeepSeek API 对微博文本进行意图分类（13种fine_intent标签）
"""

import os
import sys
import asyncio
from pathlib import Path
from typing import Dict, Optional, List
from openai import AsyncOpenAI
from dotenv import load_dotenv
import json
import random

load_dotenv()

# 添加FUSE目录到Python路径以支持导入
SCRIPT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

# API 配置 (DeepSeek API，兼容OpenAI格式)
API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("ZHIPU_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = "deepseek-chat"

# 有效标签集合（13种fine_intent标签）
VALID_LABELS = {
    '资讯-提问', '资讯-求证', '资讯-推测', '资讯-分享',
    '观点-赞扬', '观点-批评', '观点-指责', '观点-抱怨',
    '建议-建议', '建议-呼吁',
    '表达-吐槽', '表达-调侃', '表达-抒发'
}

# 分类标准（v2：基于baseline人工标注校准后的版本）
CLASSIFICATION_STANDARD = """
## 分类标准 (4大类, 13小类)

### 1. 资讯类 (4小类)
核心判断：用户是否在传递/获取/分析信息。

**提问**: 提出具体问题，寻求答案。包括：求助类问题("这是什么原因")、知识类问题("为什么...")、操作类问题("怎么办")。即使语气不满，只要核心是提问，仍归此类。

**求证**: 对已有信息表示怀疑，要求核实。包括：质疑消息真实性("真的假的？")、质疑报道准确性("大陆真的没有瞒报吗")、要求给出解释("这是谁干的？")。注意：反问句式表达怀疑也属于求证。

**推测**: 基于已有线索进行推理和猜测，但不确信。包括：个人判断("我觉得应该是...")、逻辑推理("从...来看，可能是...")。

**分享**: 分享个人经历、见闻、新闻链接、视频等。包括：转述新闻、分享个人日常经历、描述梦境、描述观看影视的感受、分享视频链接。关键：只要是"告诉别人一件事"就算分享。

### 2. 观点类 (4小类)
核心判断：用户是否在对某事物做出主观价值判断。

**赞扬**: 表达正面评价、认可、赞赏。包括：夸赞具体事物("干得漂亮")、表示支持("早该这样了")、满意感叹("好神奇！")。极短文本如"辛苦"通常也是赞扬。注意：反讽语气的"赞扬"不算此类。

**批评**: 对具体事物/现象/产品/服务指出缺点或不满，有明确批评对象但不一定是特定责任人。包括：评价某产品不好("这个功能太烂了")、评论某事不对劲、对现象表示不满。与"指责"的区别：批评对象是事物/现象，不是人/机构。

**指责**: 矛头明确指向**具体的人、机构或组织**，要求其负责或给说法。包括："监管部门必须给个说法"、"老板太过分了"。关键：有明确的被指责对象(人/组织/机构)。

**抱怨**: 表达对个人生活的不满、困扰、烦恼，重点在**描述自己的困境**，而非指责别人。包括："心情不好"、"累死了"、"烦死了"、"生活太难了"。与"抒发"的区别：抱怨侧重描述具体困境和不满状态，抒发侧重纯粹情绪爆发。

### 3. 建议类 (2小类)
核心判断：用户是否在提出解决方案或号召行动。

**建议**: 提出具体的、可操作的建议或提醒。包括："建议增加几个窗口"、"开车得小心"、"注意安全"。即使是极短如"别吃了！"如果是对他人的建议也算。注意：如果只是说"应该..."但不针对具体方案，更偏向观点。

**呼吁**: 号召大家共同行动，具有社会性/群体性。包括："大家转起来"、"请政府启动一级响应"。与"建议"的区别：呼吁面向群体，建议面向个人或具体场景。

### 4. 表达类 (3小类)
核心判断：侧重情绪宣泄、修辞手法，而非传递信息或做出判断。

**吐槽**: 用讽刺、挖苦、阴阳怪气的方式表达不满。通常有"反转"、"对比"、"夸张"等修辞手法。包括："如果一个人用别人的东西比自己的还顺手，我真想给你点个赞"（反讽）、"瑞金医院的人已经不能用多来形容了"（夸张挖苦）。与"抱怨"的区别：吐槽有技巧性和幽默感，抱怨更直白。

**调侃**: 轻松、玩笑、自嘲式的表达，不带有真正的负面情绪。包括："吃瓜群众表示看不懂"、"我就是一个大写的电子用品白痴"（自嘲）。与"吐槽"的区别：调侃语气轻松愉快，吐槽有不满。

**抒发**: **纯粹的、强烈的情绪爆发和宣泄**，通常伴随感叹词、重复、感叹号。包括：愤怒爆发("气死我了！")、悲伤发泄("哭死")、崩溃感("我的内心已经是崩溃的")、极度疲惫("累成狗")。也可能是含义不明的简短情绪表达。与"抱怨"的区别：抒发更情绪化、更激烈，没有在讲道理；抱怨在描述具体困境。与"吐槽"的区别：抒发没有修辞技巧，是直接的情绪宣泄。

## 关键区分规则

### 表达-抒发 vs 观点-抱怨
- **抒发**: 情绪爆发型，大量感叹号/重复词/粗口，核心是"我在发泄"。如："气死我了气死我了气死我了！！！！！！"
- **抱怨**: 困境描述型，在说"我很烦因为..."，核心是描述困难。如："心情不好，非常糟糕为什么是这样"

### 表达-吐槽 vs 表达-抒发
- **吐槽**: 有技巧的讽刺，通常包含反转/对比/夸张，带有"聪明"的不满。如："这都什么事啊太不靠谱了"
- **抒发**: 无技巧的直白爆发，纯粹的骂或哭。如："卧槽"、"累的要死"

### 观点-赞扬 vs 表达-抒发
- **赞扬**: 对某事某人表示认可/赞赏。如："干得漂亮"、"早该这样了"
- **抒发**: 正面情绪但不是对某具体事物的评价。如单纯的"开心"（无对象）

### 资讯-分享 vs 表达-抒发
- **分享**: 在"告诉别人一件事"，有具体内容（新闻、经历、故事）。如"梦见王思聪是我男朋友"是分享个人梦境
- **抒发**: 在"表达一种感受"，没有具体事件要传达。如"真正的绝望并没有嫉妒和眼泪"

### 资讯-求证 vs 表达-抒发
- **求证**: 有明确的质疑对象和怀疑态度。如"真的假的？"、"大陆真的没有瞒报吗"
- **抒发**: 只是情绪化表达，没有质疑。如"这是怎么回事"如果是纯困惑=提问，如果是愤怒=抒发

## 优先级判断规则
- 有明确批评对象(人/机构)→ 观点-指责
- 有具体不满对象(事物/现象) → 观点-批评
- 在骂人但无具体对象 → 表达-抒发
- 有讽刺/挖苦技巧 → 表达-吐槽
- 纯粹情绪爆发(粗口/重复/感叹号) → 表达-抒发
- 描述个人困境 → 观点-抱怨
- 分享经历/故事/新闻 → 资讯-分享
- 提出建议/提醒 → 建议-建议
- 号召群体行动 → 建议-呼吁

## 边缘情况处理
- 微博转发链（如 //@某人）：标注发帖者本人的意图，不考虑被转发内容
- 极短文本（<5字）：根据语气和情绪推测，"辛苦"、"好的" → 观点-赞扬
- emoji-only：根据表情判断情绪和意图
- 纯URL：归为【资讯-分享】
"""


def load_few_shot_examples(schema_path: Optional[str] = None) -> str:
    """
    从Task 0的schema.json加载few-shot示例（每类2-3条）

    Args:
        schema_path: schema.json文件路径，默认使用FUSE/M1_感知层/data/01_labeled/deepseek/schema.json

    Returns:
        Few-shot示例字符串
    """
    if schema_path is None:
        schema_path = str(SCRIPT_DIR / "data" / "deepseek_labeled" / "schema.json")

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    examples = schema.get("few_shot_examples", {})

    # 为每类随机选择2-3条示例
    selected_examples = []
    for label in VALID_LABELS:
        if label in examples and len(examples[label]) > 0:
            # 随机选择2-3条（如果有足够的示例）
            num_examples = min(3, len(examples[label]))
            num_examples = max(2, num_examples)  # 至少2条
            chosen = random.sample(examples[label], num_examples)

            for idx, ex in enumerate(chosen, 1):
                selected_examples.append(f"示例{len(selected_examples)+1}:\n文本: \"{ex['text']}\"\n意图: {label}\n")

    return "## 示例\n\n" + "\n".join(selected_examples)


def build_system_prompt() -> str:
    """
    构建完整的system prompt（包含分类标准+few-shot示例+输出格式）

    Returns:
        System prompt字符串
    """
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


# 并发控制
MAX_CONCURRENT = 10  # 最大并发请求数（Task 1要求：Semaphore(10)）
TEXT_MAX_LENGTH = 500  # 文本最大长度
CHECKPOINT_INTERVAL = 100  # 每100条保存checkpoint
REQUEST_TIMEOUT = 30  # 超时时间30秒
MAX_RETRIES = 3  # 最多重试3次


async def classify_single(text: str, temperature: float = 0.1) -> Dict:
    """
    单条文本分类（带retry和timeout）

    Args:
        text: 待分类文本

    Returns:
        Dict with keys: label, confidence, reasoning
    """
    if not API_KEY:
        print("[WARNING] DEEPSEEK_API_KEY 未设置，返回fallback结果")
        return {
            "label": "表达-抒发",
            "confidence": 1,
            "reasoning": "API Key未设置，使用fallback"
        }

    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    system_prompt = build_system_prompt()
    truncated = text[:TEXT_MAX_LENGTH]

    for attempt in range(MAX_RETRIES):
        try:
            response = await asyncio.wait_for(
                client.chat.completions.create(
                    model=MODEL,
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

            # 验证标签合法性
            if label in VALID_LABELS:
                confidence = result.get("confidence", 5)
                reasoning = result.get("reasoning", "")
                return {
                    "label": label,
                    "confidence": min(10, max(1, confidence)),  # 确保1-10范围
                    "reasoning": reasoning
                }

            # 标签不合法，重试
            if attempt == 0:
                # 第一次重试时使用增强prompt
                retry_prompt = system_prompt + f"\n\n## 严格提醒\n你必须从以下有效标签中选择:\n" + ", ".join(sorted(VALID_LABELS)) + "\n只输出JSON，不要输出其他内容。"

                response = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=MODEL,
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
                        confidence = retry_result.get("confidence", 5)
                        reasoning = retry_result.get("reasoning", "")
                        return {
                            "label": retry_label,
                            "confidence": min(10, max(1, confidence)),
                            "reasoning": reasoning
                        }

            # 仍然失败，等待后重试
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** attempt)

        except asyncio.TimeoutError:
            print(f"[WARNING] API超时 (attempt {attempt+1}/{MAX_RETRIES})")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** attempt)

        except Exception as e:
            print(f"[WARNING] API调用失败 (attempt {attempt+1}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(1.5 ** attempt)

    # 所有重试耗尽，返回fallback
    return {
        "label": "表达-抒发",
        "confidence": 1,
        "reasoning": "API调用失败，使用fallback"
    }


async def batch_classify(texts: List[str], checkpoint_path: Optional[str] = None, temperature: float = 0.1) -> List[Dict]:
    """
    批量异步分类（带Semaphore限流和checkpoint断点续传）

    Args:
        texts: 待分类文本列表
        checkpoint_path: checkpoint文件路径（可选，支持断点续传）

    Returns:
        List of classification results
    """
    if not API_KEY:
        print("[WARNING] DEEPSEEK_API_KEY 未设置，全部返回fallback")
        return [
            {"label": "表达-抒发", "confidence": 1, "reasoning": "API Key未设置"}
            for _ in texts
        ]

    # 尝试从checkpoint恢复
    results = []
    start_index = 0

    if checkpoint_path and Path(str(checkpoint_path)).exists():
        with open(str(checkpoint_path), "r", encoding="utf-8") as f:
            saved_data = json.load(f)
            results = saved_data.get("results", [])
            start_index = saved_data.get("next_index", 0)
            print(f"[CHECKPOINT] 从checkpoint恢复，已标注 {start_index} 条")

        # 验证checkpoint完整性
        if len(results) != start_index:
            print(f"[WARNING] checkpoint数据不完整 (results={len(results)}, index={start_index})，重新开始")
            results = []
            start_index = 0

    # 处理剩余文本
    remaining_texts = texts[start_index:]
    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)
    system_prompt = build_system_prompt()

    async def classify_with_semaphore(text: str, index: int) -> Dict:
        async with semaphore:
            truncated = text[:TEXT_MAX_LENGTH]

            for attempt in range(MAX_RETRIES):
                try:
                    response = await asyncio.wait_for(
                        client.chat.completions.create(
                            model=MODEL,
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
                            "confidence": min(10, max(1, confidence)),
                            "reasoning": reasoning,
                            "index": index
                        }

                    # 标签不合法，第一次重试时使用增强prompt
                    if attempt == 0:
                        retry_prompt = system_prompt + "\n\n## 严格提醒\n你必须从以下有效标签中选择:\n" + ", ".join(sorted(VALID_LABELS)) + "\n只输出JSON，不要输出其他内容。"

                        response = await asyncio.wait_for(
                            client.chat.completions.create(
                                model=MODEL,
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
                                confidence = retry_result.get("confidence", 5)
                                reasoning = retry_result.get("reasoning", "")
                                return {
                                    "label": retry_label,
                                    "confidence": min(10, max(1, confidence)),
                                    "reasoning": reasoning,
                                    "index": index
                                }

                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(1.5 ** attempt)

                except asyncio.TimeoutError:
                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(1.5 ** attempt)

                except Exception as e:
                    if attempt < MAX_RETRIES - 1:
                        await asyncio.sleep(1.5 ** attempt)

            # 所有重试耗尽
            return {
                "label": "表达-抒发",
                "confidence": 1,
                "reasoning": "API调用失败，使用fallback",
                "index": index
            }

    # 创建任务
    tasks = [
        classify_with_semaphore(text, start_index + i)
        for i, text in enumerate(remaining_texts)
    ]

    # 批量执行（每CHECKPOINT_INTERVAL条保存一次）
    for i in range(0, len(tasks), CHECKPOINT_INTERVAL):
        batch = tasks[i:i + CHECKPOINT_INTERVAL]
        batch_results = await asyncio.gather(*batch)
        results.extend(batch_results)

        # 保存checkpoint
        if checkpoint_path:
            checkpoint_data = {
                "results": results,
                "next_index": start_index + i + len(batch_results)
            }
            with open(str(checkpoint_path), "w", encoding="utf-8") as f:
                json.dump(checkpoint_data, f, ensure_ascii=False, indent=2)
            print(f"[CHECKPOINT] 已保存 {len(results)} 条结果到 {checkpoint_path}")

    # 按index排序（确保顺序）
    results.sort(key=lambda x: x.get("index", 0))

    # 移除index字段（仅用于内部排序）
    for result in results:
        result.pop("index", None)

    return results


# 测试函数（用于QA验证）
async def test_api():
    """测试API连通性"""
    print("测试DeepSeek API连通性...")
    result = await classify_single("这是什么鬼？谁能解释一下？")
    print(f"测试结果: {result}")
    return result


if __name__ == "__main__":
    # 运行简单测试
    asyncio.run(test_api())
