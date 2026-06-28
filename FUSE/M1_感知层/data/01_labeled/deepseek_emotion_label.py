"""
DeepSeek情感分类标注脚本
使用 DeepSeek API 对微博文本进行情感分类（6种emotion标签：angry/fear/happy/neutral/sad/surprise）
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
API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = "deepseek-chat"

# 有效情感集合（6类SMP2020标准）
VALID_EMOTIONS = {
    'angry', 'fear', 'happy', 'neutral', 'sad', 'surprise'
}

# 并发控制
MAX_CONCURRENT = 10  # 最大并发请求数
TEXT_MAX_LENGTH = 500  # 文本最大长度
CHECKPOINT_INTERVAL = 50  # 每50条保存checkpoint（比intent的100更频繁）
REQUEST_TIMEOUT = 30  # 超时时间30秒
MAX_RETRIES = 3  # 最多重试3次

# 情感分类标准（SMP2020 6类）
EMOTION_CLASSIFICATION_STANDARD = """
## 情感分类标准 (6类)

### 1. angry (愤怒)
核心判断：表达生气、愤怒、不满、愤慨等强烈负面情绪，通常有明确的愤怒对象或触发原因。

**典型特征**：
- 使用愤怒词汇：气死、讨厌、烦、滚、去死等
- 使用感叹号、重复词表达愤怒强度
- 有具体愤怒对象（人、机构、现象）
- 语气激烈、冲动

**示例**：
- "气死我了！这都什么事啊！"
- "太不靠谱了这种人！"
- "真的烦死了滚远点"

### 2. fear (恐惧)
核心判断：表达害怕、担忧、焦虑、恐慌等情绪，面对潜在威胁或不确定性时的负面反应。

**典型特征**：
- 使用恐惧词汇：怕、恐怖、可怕、担心、害怕等
- 表达对未来的担忧或对现状的恐慌
- 可能涉及健康、安全、经济等威胁
- 语气紧张、不安

**示例**：
- "太可怕了[惊恐]"
- "真的很担心疫情扩散"
- "感觉就要步入深渊却没办法阻止"

### 3. happy (高兴)
核心判断：表达开心、愉快、满足、期待等正面情绪，对事物或事件感到满意或兴奋。

**典型特征**：
- 使用正面词汇：开心、高兴、哈哈、不错、好等
- 表达满意、期待、享受的态度
- 语气轻松、愉快
- 可能包含emoji表达喜悦

**示例**：
- "少女心一周回血一次【满床打滚儿ing"
- "太棒了终于解决了"
- "开心的一天[鲜花]"

### 4. neutral (中性)
核心判断：无明显情绪色彩，客观陈述事实、信息或观点，情绪平和或难以判断。

**典型特征**：
- 纯粹的信息传递、事实陈述
- 语气平和、冷静
- 没有明显的情绪词汇或符号
- 侧重于"说一件事"而非"表达感受"

**示例**：
- "今天天气不错"
- "刚刚看到一个新闻"
- "分享一个链接"

### 5. sad (悲伤)
核心判断：表达伤心、难过、失落、绝望等负面情绪，通常与损失、离别、困境相关。

**典型特征**：
- 使用悲伤词汇：难过、哭、泪、伤心、绝望等
- 表达失落、无助、痛苦的情绪
- 语气低沉、压抑
- 可能涉及离别、失败、困境等主题

**示例**：
- "团圆过后又是离别[泪][泪]"
- "哭了"
- "心里真的很难受"

### 6. surprise (惊讶)
核心判断：表达惊讶、震惊、意外等情绪，通常是对意料之外信息的反应。

**典型特征**：
- 使用惊讶词汇：天啊、什么、竟然、居然等
- 表达意外、震惊的态度
- 语气夸张、感叹
- 通常由意外事件触发

**示例**：
- "才知道李茂和弦子是一对，天啊"
- "什么情况？？？"
- "真的没想到会这样"

## 关键区分规则

### angry vs fear
- **angry**: 有明确的愤怒对象，表达"我不满/我生气"
- **fear**: 面对威胁的担忧，表达"我怕/我担心"

### angry vs sad
- **angry**: 情绪激烈、有攻击性，通常想"发泄"
- **sad**: 情绪低沉、压抑，通常在"承受"

### happy vs neutral
- **happy**: 有明显的正面情绪词汇或符号
- **neutral**: 纯粹陈述事实，无情绪色彩

### surprise vs angry
- **surprise**: 对意外事件的反应，情绪方向不固定（可能是正面也可能是负面）
- **angry**: 明确的负面愤怒，有攻击性

### surprise vs fear
- **surprise**: 短暂的惊讶反应，不持续
- **fear**: 持续的担忧焦虑，面向未来

## 边缘情况处理
- 混合情绪：判断主导情绪（强度最高的那个）
- 微短文本（<5字）：根据语气词和标点判断
- emoji-only：根据表情判断情绪
- 纯URL：归为neutral
- 难以判断：优先选择neutral或sad（低情绪文本）
"""


def load_few_shot_examples(schema_path: Optional[str] = None) -> str:
    """
    从Task 0的schema.json加载few-shot示例（每类2-3条）

    Args:
        schema_path: schema.json文件路径，默认使用FUSE/M1_感知层/data/01_labeled/deepseek/schema.json

    Returns:
        Few-shot示例字符串（按情感组织）
    """
    if schema_path is None:
        schema_path = str(SCRIPT_DIR / "data" / "deepseek_labeled" / "schema.json")

    with open(schema_path, "r", encoding="utf-8") as f:
        schema = json.load(f)

    # 收集所有情感类别的示例
    emotion_examples = {}

    # 遍历所有意图类别的示例，按情感分组
    for intent_label, examples in schema.get("few_shot_examples", {}).items():
        for ex in examples:
            emotion = ex.get("emotion", "")
            if emotion and emotion in VALID_EMOTIONS:
                if emotion not in emotion_examples:
                    emotion_examples[emotion] = []
                emotion_examples[emotion].append(ex['text'])

    # 为每类随机选择2-3条示例
    selected_examples = []
    for emotion in sorted(VALID_EMOTIONS):
        if emotion in emotion_examples and len(emotion_examples[emotion]) > 0:
            # 随机选择2-3条（如果有足够的示例）
            num_examples = min(3, len(emotion_examples[emotion]))
            num_examples = max(2, num_examples)  # 至少2条
            chosen = random.sample(emotion_examples[emotion], num_examples)

            for idx, text in enumerate(chosen, 1):
                selected_examples.append(f"示例{len(selected_examples)+1}:\n文本: \"{text}\"\n情感: {emotion}\n")

    return "## 示例\n\n" + "\n".join(selected_examples)


def build_system_prompt() -> str:
    """
    构建完整的system prompt（包含情感分类标准+few-shot示例+输出格式）

    Returns:
        System prompt字符串
    """
    few_shot = load_few_shot_examples()

    return f"""你是一个专业的社交媒体文本情感标注助手。你的任务是对给定的中文微博文本进行情感分类。

{EMOTION_CLASSIFICATION_STANDARD}

{few_shot}

## 输出格式
你必须只输出一个JSON对象，包含以下字段：
- "emotion": 情感标签（必须是6种有效标签之一：angry/fear/happy/neutral/sad/surprise）
- "confidence": 置信度（1-10的整数，10表示非常确定）
- "reasoning": 简短的理由（不超过50字）

示例输出：
{{"emotion": "angry", "confidence": 9, "reasoning": "愤怒词汇+感叹号表达强烈不满"}}

现在请分析以下微博文本的情感：
"""


async def classify_single(text: str, temperature: float = 0.1) -> Dict:
    """
    单条文本情感分类（带retry和timeout）

    Args:
        text: 待分类文本

    Returns:
        Dict with keys: emotion, confidence, reasoning
    """
    if not API_KEY:
        print("[WARNING] DEEPSEEK_API_KEY 未设置，返回fallback结果")
        return {
            "emotion": "neutral",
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
            emotion = result.get("emotion", "")

            # 验证情感合法性
            if emotion in VALID_EMOTIONS:
                confidence = result.get("confidence", 5)
                reasoning = result.get("reasoning", "")
                return {
                    "emotion": emotion,
                    "confidence": min(10, max(1, confidence)),  # 确保1-10范围
                    "reasoning": reasoning
                }

            # 情感不合法，重试
            if attempt == 0:
                # 第一次重试时使用增强prompt
                retry_prompt = system_prompt + f"\n\n## 严格提醒\n你必须从以下有效情感标签中选择:\n" + ", ".join(sorted(VALID_EMOTIONS)) + "\n只输出JSON，不要输出其他内容。"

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
                    retry_emotion = retry_result.get("emotion", "")
                    if retry_emotion in VALID_EMOTIONS:
                        confidence = retry_result.get("confidence", 5)
                        reasoning = retry_result.get("reasoning", "")
                        return {
                            "emotion": retry_emotion,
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
        "emotion": "neutral",
        "confidence": 1,
        "reasoning": "API调用失败，使用fallback"
    }


async def batch_classify(texts: List[str], checkpoint_path: Optional[str] = None, temperature: float = 0.1) -> List[Dict]:
    """
    批量异步情感分类（带Semaphore限流和checkpoint断点续传）

    Args:
        texts: 待分类文本列表
        checkpoint_path: checkpoint文件路径（可选，支持断点续传）

    Returns:
        List of classification results
    """
    if not API_KEY:
        print("[WARNING] DEEPSEEK_API_KEY 未设置，全部返回fallback")
        return [
            {"emotion": "neutral", "confidence": 1, "reasoning": "API Key未设置"}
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
                    emotion = result.get("emotion", "")

                    if emotion in VALID_EMOTIONS:
                        confidence = result.get("confidence", 5)
                        reasoning = result.get("reasoning", "")
                        return {
                            "emotion": emotion,
                            "confidence": min(10, max(1, confidence)),
                            "reasoning": reasoning,
                            "index": index
                        }

                    # 情感不合法，第一次重试时使用增强prompt
                    if attempt == 0:
                        retry_prompt = system_prompt + "\n\n## 严格提醒\n你必须从以下有效情感标签中选择:\n" + ", ".join(sorted(VALID_EMOTIONS)) + "\n只输出JSON，不要输出其他内容。"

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
                            retry_emotion = retry_result.get("emotion", "")
                            if retry_emotion in VALID_EMOTIONS:
                                confidence = retry_result.get("confidence", 5)
                                reasoning = retry_result.get("reasoning", "")
                                return {
                                    "emotion": retry_emotion,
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
                "emotion": "neutral",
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


async def main():
    """
    主函数：加载MISSING记录，调用DeepSeek API进行情感分类，保存结果
    """
    import argparse

    parser = argparse.ArgumentParser(description="DeepSeek情感分类标注脚本")
    parser.add_argument("--input", type=str, default="data/labeled_with_emotion.jsonl", help="输入文件路径（labeled_with_emotion.jsonl）")
    parser.add_argument("--output", type=str, default="data/deepseek_labeled/emotion_checkpoint.jsonl", help="输出文件路径")
    parser.add_argument("--checkpoint", type=str, default="data/deepseek_labeled/emotion_checkpoint.json", help="checkpoint文件路径")
    parser.add_argument("--temperature", type=float, default=0.1, help="API temperature参数")
    args = parser.parse_args()

    input_path = SCRIPT_DIR / args.input
    output_path = SCRIPT_DIR / args.output
    checkpoint_path = SCRIPT_DIR / args.checkpoint

    # 读取输入文件
    print(f"[INFO] 读取输入文件: {input_path}")
    missing_records = []

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line.strip())
            # 过滤emotion='MISSING'的记录
            if record.get("emotion") == "MISSING":
                missing_records.append(record)

    print(f"[INFO] 找到 {len(missing_records)} 条需要标注的记录")

    if len(missing_records) == 0:
        print("[INFO] 没有需要标注的记录，退出")
        return

    # 提取文本
    texts = [record.get("text", "") for record in missing_records]

    # 调用API进行情感分类
    print(f"[INFO] 开始调用DeepSeek API进行情感分类（共{len(texts)}条）")
    results = await batch_classify(texts, checkpoint_path=str(checkpoint_path), temperature=args.temperature)

    # 保存结果
    print(f"[INFO] 保存结果到: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"[INFO] 完成！共标注 {len(results)} 条记录")

    # 统计情感分布
    emotion_counts = {}
    for result in results:
        emotion = result.get("emotion", "unknown")
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

    print("[INFO] 情感分布:")
    for emotion, count in sorted(emotion_counts.items()):
        print(f"  {emotion}: {count}")


# 测试函数（用于QA验证）
async def test_api():
    """测试API连通性"""
    print("测试DeepSeek API连通性...")
    result = await classify_single("气死我了！这都什么事啊！")
    print(f"测试结果: {result}")
    return result


if __name__ == "__main__":
    # 运行主函数
    asyncio.run(main())
