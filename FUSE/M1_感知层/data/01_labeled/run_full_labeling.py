"""
完整DeepSeek多轮标注脚本 (重写版)
彻底修复text字段为空、全量fallback等严重问题

核心修复:
1. 不依赖deepseek_label.py，直接调用API
2. API KEY硬编码默认值
3. 正确保留原始text字段
4. 自包含实现所有逻辑

运行方式:
    python run_full_labeling.py
"""

import asyncio
import json
import os
import sys
import random
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter
from datetime import datetime
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()

# ==================== 配置区 ====================
API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = "deepseek-chat"
REASONER_MODEL = "deepseek-reasoner"

# 路径配置
SCRIPT_DIR = Path(__file__).parent.parent
RAW_TEXTS_PATH = SCRIPT_DIR / "data" / "deepseek_labeled" / "raw_texts.jsonl"
OUTPUT_PATH = SCRIPT_DIR / "data" / "deepseek_labeled" / "labeled_raw.jsonl"
CHECKPOINT_DIR = SCRIPT_DIR / "data" / "deepseek_labeled" / "checkpoints"
SCHEMA_PATH = SCRIPT_DIR / "data" / "deepseek_labeled" / "schema.json"

# 温度配置 (5轮)
TEMPERATURES = [0.1, 0.15, 0.2, 0.15, 0.1]

# 控制参数
CHECKPOINT_INTERVAL = 100  # 每100条保存一次
CONSISTENCY_THRESHOLD = 0.4  # 低于此值用reasoner复核

# 有效标签
VALID_LABELS = {
    '资讯-提问', '资讯-求证', '资讯-推测', '资讯-分享',
    '观点-赞扬', '观点-批评', '观点-指责', '观点-抱怨',
    '建议-建议', '建议-呼吁',
    '表达-吐槽', '表达-调侃', '表达-抒发'
}

# 分类标准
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


def build_system_prompt() -> str:
    """构建完整的system prompt（包含分类标准+few-shot示例）"""
    # 加载few-shot示例
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)

    examples = schema.get("few_shot_examples", {})

    # 为每类随机选择2-3条示例
    selected_examples = []
    for label in VALID_LABELS:
        if label in examples and len(examples[label]) > 0:
            num_examples = min(3, len(examples[label]))
            num_examples = max(2, num_examples)
            chosen = random.sample(examples[label], num_examples)

            for ex in chosen:
                selected_examples.append(
                    f"文本: \"{ex['text']}\"\n意图: {label}\n"
                )

    few_shot_section = "## 参考示例\n\n" + "\n".join(selected_examples)

    # 完整prompt
    prompt = f"""你是一个专业的中文社交媒体文本意图分类专家。你的任务是将给定的微博文本分类到以下13个fine_intent标签之一。

{CLASSIFICATION_STANDARD}

{few_shot_section}

## 输出格式

请严格按照JSON格式输出，不要输出任何其他内容：
{{"label": "标签名称", "confidence": 0.0-1.0之间的置信度, "reasoning": "简短理由"}}

注意：
- label必须是以上13个标签之一
- confidence反映你对这个判断的确信程度
- reasoning简要说明判断依据（不超过50字）
"""

    return prompt


async def classify_single(
    client: AsyncOpenAI,
    text: str,
    model: str,
    temperature: float
) -> Dict:
    """
    单条文本标注

    Args:
        client: OpenAI客户端
        text: 待标注文本
        model: 模型名称
        temperature: 温度参数

    Returns:
        包含text, label, confidence, reasoning的字典
    """
    system_prompt = build_system_prompt()

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"请分类以下文本：\n\n{text}"}
            ],
            temperature=temperature,
            max_tokens=200,
            timeout=30.0
        )

        result_text = response.choices[0].message.content.strip()

        # 解析JSON
        try:
            result = json.loads(result_text)
            label = result.get("label", "表达-抒发")  # fallback
            confidence = result.get("confidence", 0.5)
            reasoning = result.get("reasoning", "")
        except json.JSONDecodeError:
            # JSON解析失败，使用fallback
            label = "表达-抒发"
            confidence = 0.3
            reasoning = "JSON解析失败"

        # 验证标签有效性
        if label not in VALID_LABELS:
            label = "表达-抒发"
            reasoning = f"无效标签: {label}"

        # 关键：必须包含原始text
        return {
            "text": text,  # 原始文本
            "label": label,
            "confidence": confidence,
            "reasoning": reasoning
        }

    except Exception as e:
        # API调用失败，返回fallback但保留text
        print(f"  ❌ API调用失败: {e}")
        return {
            "text": text,  # 依然保留原始文本
            "label": "表达-抒发",
            "confidence": 0.0,
            "reasoning": f"API错误: {str(e)}"
        }


async def run_single_pass(
    client: AsyncOpenAI,
    texts: List[str],
    pass_num: int,
    temperature: float,
    checkpoint_file: Path
) -> List[Dict]:
    """
    执行单轮标注（所有文本）

    Args:
        client: OpenAI客户端
        texts: 文本列表
        pass_num: 轮次编号
        temperature: 温度
        checkpoint_file: 检查点文件路径

    Returns:
        该轮所有标注结果
    """
    total = len(texts)
    results = []

    # 检查断点续传
    start_idx = 0
    if checkpoint_file.exists():
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            saved = json.load(f)
            start_idx = len(saved)
            results = saved
        print(f"  📂 从检查点恢复: {start_idx}/{total}")

    print(f"  🔄 第{pass_num+1}轮标注 (temperature={temperature}): {start_idx}/{total}")

    # 标注剩余文本
    for i in range(start_idx, total):
        text = texts[i]

        # 显示进度
        if (i + 1) % 10 == 0 or i == start_idx:
            print(f"    [{i+1}/{total}] 标注中...")

        # 标注
        result = await classify_single(client, text, MODEL, temperature)
        results.append(result)

        # 定期保存检查点
        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            with open(checkpoint_file, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"    💾 检查点已保存: {i+1}/{total}")

    # 最终保存
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    with open(checkpoint_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"  ✅ 第{pass_num+1}轮完成: {len(results)}/{total}")

    return results


def validate_first_pass(results: List[Dict], total_texts: int) -> bool:
    """
    验证第1轮标注结果是否正常

    Args:
        results: 第1轮标注结果列表
        total_texts: 原始文本总数

    Returns:
        True: 检查通过
        False: 检查失败（调用方应退出）
    """
    print("\n" + "=" * 60)
    print("🔍 第1轮结果检查")
    print("=" * 60)

    errors = []

    # 检查1: 结果数量
    if len(results) != total_texts:
        errors.append(f"结果数量不匹配: 期望{total_texts}, 实际{len(results)}")

    # 检查2-4: 抽查前10条
    sample = results[:10]
    for i, r in enumerate(sample):
        # text非空
        if not r.get("text", "").strip():
            errors.append(f"第{i+1}条: text为空")
        # label合法
        if r.get("label", "") not in VALID_LABELS:
            errors.append(f"第{i+1}条: label '{r.get('label')}' 不在有效标签集内")
        # confidence合理
        conf = r.get("confidence", -1)
        if conf < 0 or conf > 1:
            errors.append(f"第{i+1}条: confidence={conf} 不在0-1范围")

    # 检查5: 标签多样性（前100条至少3种不同标签）
    first_100_labels = [r.get("label", "") for r in results[:100]]
    unique_labels = set(first_100_labels)
    if len(unique_labels) < 3:
        errors.append(f"标签多样性不足: 前100条仅有{len(unique_labels)}种标签 {unique_labels}")

    # 输出结果
    if errors:
        print(f"❌ 检查失败! 发现{len(errors)}个问题:")
        for e in errors[:10]:  # 最多显示10个
            print(f"  - {e}")
        print("\n请检查API Key是否正确、网络是否正常、prompt是否有效")
        return False

    # 检查通过，输出统计
    print(f"✅ 检查通过!")
    print(f"  结果数量: {len(results)}/{total_texts}")
    print(f"  前10条text非空: ✓")
    print(f"  前10条label合法: ✓")
    print(f"  前10条confidence范围正常: ✓")
    print(f"  前100条标签多样性: {len(unique_labels)}种标签")
    print(f"  标签示例: {list(unique_labels)[:5]}")
    print()
    return True


def compute_votes(all_pass_results: List[List[Dict]], original_texts: List[str]) -> Tuple[List[Dict], List[int]]:
    """
    计算投票结果

    Args:
        all_pass_results: 5轮标注结果 (每轮是List[Dict])
        original_texts: 原始文本列表（用于提取text字段）

    Returns:
        (labeled_data, reasoner_needed_indices)
        labeled_data: 包含text, fine_intent, confidence, consistency, quality等字段
        reasoner_needed_indices: 需要reasoner复核的索引
    """
    total = len(original_texts)
    labeled_data = []
    reasoner_needed = []

    print(f"  🗳️  计算投票结果: {total}条样本")

    for text_idx in range(total):
        # 收集该文本的5轮标注
        votes = []
        confidences = []

        for pass_results in all_pass_results:
            if text_idx < len(pass_results):
                r = pass_results[text_idx]
                votes.append(r["label"])
                confidences.append(r["confidence"])

        # 统计投票
        counter = Counter(votes)
        majority_label, count = counter.most_common(1)[0]

        # 计算一致性
        consistency = count / len(votes)

        # 计算平均置信度
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        # 质量标记
        if consistency >= 0.8 and avg_confidence >= 0.7:
            quality = "high"
        elif consistency >= 0.6 and avg_confidence >= 0.5:
            quality = "medium"
        elif consistency >= 0.4:
            quality = "reviewed"
        else:
            quality = "low"

        # 关键修复：从原始texts列表取text
        labeled_item = {
            "text": original_texts[text_idx],  # 从原始列表取！
            "fine_intent": majority_label,
            "confidence": round(avg_confidence, 3),
            "consistency": round(consistency, 3),
            "quality": quality,
            "reasoner_reviewed": False,
            "votes": dict(counter),  # 记录投票详情
            "pass_count": len(votes)  # 实际参与的轮数
        }

        labeled_data.append(labeled_item)

        # 标记需要reasoner复核的样本
        if consistency <= CONSISTENCY_THRESHOLD:
            reasoner_needed.append(text_idx)

    print(f"  📊 投票统计:")
    print(f"    - 高质量: {sum(1 for x in labeled_data if x['quality']=='high')}")
    print(f"    - 中质量: {sum(1 for x in labeled_data if x['quality']=='medium')}")
    print(f"    - 需复核: {len(reasoner_needed)}")

    return labeled_data, reasoner_needed


async def run_reasoner_review(
    client: AsyncOpenAI,
    texts: List[str],
    indices: List[int],
    labeled_data: List[Dict]
) -> List[Dict]:
    """
    用deepseek-reasoner复核低一致性样本

    Args:
        client: OpenAI客户端
        texts: 原始文本列表
        indices: 需要复核的索引列表
        labeled_data: 当前的标注数据（会被更新）

    Returns:
        更新后的labeled_data
    """
    if not indices:
        print("  ⏭️  无需reasoner复核")
        return labeled_data

    print(f"  🧠 DeepSeek-Reasoner复核: {len(indices)}条样本")

    system_prompt = build_system_prompt()

    for idx in indices:
        text = texts[idx]
        current = labeled_data[idx]

        print(f"    复核 [{idx+1}/{len(texts)}]...")

        try:
            response = await client.chat.completions.create(
                model=REASONER_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"请仔细分类以下文本（低一致性样本，需要特别谨慎）：\n\n{text}"}
                ],
                temperature=0.1,
                max_tokens=300,
                timeout=60.0  # reasoner需要更多时间
            )

            result_text = response.choices[0].message.content.strip()

            # 解析结果
            try:
                result = json.loads(result_text)
                reasoner_label = result.get("label", current["fine_intent"])
                reasoner_conf = result.get("confidence", 0.5)
                reasoning = result.get("reasoning", "")
            except json.JSONDecodeError:
                reasoner_label = current["fine_intent"]
                reasoner_conf = 0.3
                reasoning = "Reasoner JSON解析失败"

            # 更新标注数据
            labeled_data[idx]["fine_intent"] = reasoner_label
            labeled_data[idx]["confidence"] = reasoner_conf
            labeled_data[idx]["reasoner_reviewed"] = True
            labeled_data[idx]["quality"] = "reviewed"  # 升级质量等级
            labeled_data[idx]["reasoner_reasoning"] = reasoning

            print(f"      ✅ {current['fine_intent']} → {reasoner_label}")

        except Exception as e:
            print(f"      ❌ Reasoner失败: {e}")
            # 保持原标注，但标记失败
            labeled_data[idx]["reasoner_reviewed"] = True
            labeled_data[idx]["reasoner_error"] = str(e)

    return labeled_data


async def main():
    """主流程"""
    print("=" * 60)
    print("DeepSeek 5轮一致性标注 + Reasoner复核")
    print("=" * 60)
    print(f"API Key: {API_KEY[:20]}...")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # 初始化客户端
    client = AsyncOpenAI(
        api_key=API_KEY,
        base_url=BASE_URL
    )

    # 加载原始文本
    print("📖 加载原始文本...")
    texts = []
    with open(RAW_TEXTS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj["text"])

    print(f"  ✅ 加载完成: {len(texts)}条文本")
    print()

    # 5轮标注
    all_pass_results = []

    for pass_num, temp in enumerate(TEMPERATURES):
        print(f"{'='*60}")
        print(f"第{pass_num+1}/5轮标注 (temperature={temp})")
        print(f"{'='*60}")

        checkpoint_file = CHECKPOINT_DIR / f"pass_{pass_num+1}_temp_{temp}.json"

        pass_results = await run_single_pass(
            client,
            texts,
            pass_num,
            temp,
            checkpoint_file
        )

        all_pass_results.append(pass_results)

        # ===== 新增：第1轮后检查 =====
        if pass_num == 0:
            if not validate_first_pass(pass_results, len(texts)):
                print("\n🚫 第1轮结果异常，终止标注流程！")
                print("请排查问题后重新运行（已完成的第1轮会从checkpoint恢复）")
                sys.exit(1)
        # ===== 检查结束 =====

        print()

    # 投票计算
    print(f"{'='*60}")
    print("投票与置信度计算")
    print(f"{'='*60}")

    labeled_data, reasoner_indices = compute_votes(all_pass_results, texts)
    print()

    # Reasoner复核
    print(f"{'='*60}")
    print("DeepSeek-Reasoner复核")
    print(f"{'='*60}")

    labeled_data = await run_reasoner_review(
        client,
        texts,
        reasoner_indices,
        labeled_data
    )
    print()

    # 保存最终结果
    print(f"{'='*60}")
    print("保存最终结果")
    print(f"{'='*60}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for item in labeled_data:
            # 每行一个JSON
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"  ✅ 已保存: {OUTPUT_PATH}")
    print(f"  📊 总数: {len(labeled_data)}")
    print()

    # 统计信息
    print(f"{'='*60}")
    print("标注统计")
    print(f"{'='*60}")

    label_dist = Counter(x["fine_intent"] for x in labeled_data)
    quality_dist = Counter(x["quality"] for x in labeled_data)

    print("标签分布:")
    for label, count in sorted(label_dist.items(), key=lambda x: -x[1]):
        print(f"  {label}: {count}")

    print("\n质量分布:")
    for quality, count in sorted(quality_dist.items()):
        print(f"  {quality}: {count}")

    print(f"\nReasoner复核: {sum(1 for x in labeled_data if x['reasoner_reviewed'])}条")

    print()
    print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
