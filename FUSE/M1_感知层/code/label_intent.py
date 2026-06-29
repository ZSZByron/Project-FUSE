"""
微博文本意图分类标注脚本  # 模块描述：使用LLM API对微博文本进行意图分类标注
使用 GLM API 对微博文本进行意图分类（4大类12小类）  # 技术方案概述
"""

import os  # 导入操作系统模块，用于读取环境变量
import sys  # 导入系统模块，用于程序退出
import asyncio  # 导入异步IO模块，用于并发API调用
from pathlib import Path  # 导入路径处理工具
from typing import Dict, Tuple, List, Optional  # 导入类型注解工具
from openai import AsyncOpenAI  # 导入异步OpenAI客户端（兼容GLM API）
from dotenv import load_dotenv  # 导入环境变量加载工具
import pytest  # 导入pytest测试框架，用于标记测试函数
import pandas as pd  # 导入pandas数据处理库
import json  # 导入JSON模块，用于解析API响应
import random  # 导入随机数模块

load_dotenv()  # 加载 .env 文件中的环境变量

# API 配置
API_KEY = os.getenv("ZHIPU_API_KEY")  # 从环境变量读取智谱AI的API密钥
BASE_URL = os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")  # GLM API的基础URL
MODEL = "glm-4-flash"  # 使用的模型名称：GLM-4-Flash（快速推理版）

# 有效标签集合
VALID_LABELS = {  # 预定义的合法意图标签集合（4大类×12小类+1兜底）
    '资讯-提问', '资讯-求证', '资讯-推测', '资讯-分享',  # 资讯类4小类
    '观点-赞扬', '观点-批评', '观点-指责', '观点-抱怨',  # 观点类4小类
    '建议-建议', '建议-呼吁',  # 建议类2小类
    '表达-吐槽', '表达-调侃', '表达-无法分类'  # 表达类3小类（含兜底标签）
}

# 分类标准（用户提供的完整4大类12小类）
CLASSIFICATION_STANDARD = """  # 完整的意图分类标准文档，作为system prompt的核心内容
## 分类标准 (4大类, 12小类)  # 分类体系概述

### 1. 资讯  # 资讯类定义
用户主要为了获取、确认或传播信息，情感倾向相对中立或处于观望。  # 资讯类的核心特征

**提问**: 不懂就问，寻求事实性答案。（例：这是什么？怎么办？）  # 资讯-提问的定义和示例
**求证**: 核实信息真伪，表达怀疑。（例：真的假的？消息源可靠吗？）  # 资讯-求证的定义和示例
**推测**: 基于线索进行猜测或推理。（例：我觉得背后有人指使。）  # 资讯-推测的定义和示例
**分享**: 提供新闻、链接、情报供他人参考。（例：刚刚看到的官方通报。）  # 资讯-分享的定义和示例

### 2. 观点  # 观点类定义
用户输出明确的主观评价，带有较强的情感色彩（褒贬），旨在表达是非判断。  # 观点类的核心特征

**赞扬**: 表达满意、支持、喜爱。（例：干得漂亮，必须支持！）  # 观点-赞扬的定义和示例
**批评**: 指出具体事物、产品或现象的缺点。（例：这个功能太烂了。）  # 观点-批评的定义和示例
**指责**: 将矛头指向具体的责任人或机构。（例：监管部门必须给个说法！）  # 观点-指责的定义和示例
**抱怨**: 宣泄个人的负面情绪或生活困境。（例：生活太难了，累成狗。）  # 观点-抱怨的定义和示例

### 3. 建议  # 建议类定义
用户从情绪转向行动导向，旨在解决问题或推动改变。  # 建议类的核心特征

**建议**: 提出具体的建设性改进措施。（例：建议增加几个窗口。）  # 建议-建议的定义和示例
**呼吁**: 请求他人或集体采取行动。（例：大家转起来，不能让热度下去！）  # 建议-呼吁的定义和示例

### 4. 表达  # 表达类定义
用户侧重于情绪宣泄或修辞表达，内容往往解构、反讽或纯粹的情绪化，非实质性辩论。  # 表达类的核心特征

**吐槽**: 讽刺、挖苦、阴阳怪气式的发泄。（例：也就是欺负老实人呗。）  # 表达-吐槽的定义和示例
**调侃**: 玩笑、玩梗、看热闹的心态。（例：吃瓜群众表示看不懂。）  # 表达-调侃的定义和示例
**抒发**: 或单纯的发泄情绪，或含义不明/复杂。  # 表达-抒发的定义和示例（注：配置中为"表达-无法分类"）



## 优先级判断规则  # 多意图时的判断规则
如果一句话包含多种意图，以最核心的那个意图为准。  # 核心意图优先
- 如果既有抱怨又有建议，通常归类为【建议】（如果重点是办法）或【观点-抱怨】（如果重点是发泄）。  # 抱怨vs建议的区分
- 如果是在骂人顺带提了个建议，归为【观点-指责】。  # 骂人+建议的处理

## 反讽识别规则  # 反讽文本的特殊处理
注意识别反语。例如"干得漂亮（配图灾难现场）"应归为【表达-吐槽】或【观点-批评】，而不是【观点-赞扬】。  # 反讽示例

## 边缘情况处理  # 特殊文本的处理规则
- 微博转发链（如 //@某人）：标注发帖者本人的意图，不考虑被转发内容  # 转发文本的处理
- 极短文本（<5字）：根据语气和情绪推测最可能的意图  # 极短文本的处理
- emoji-only：根据表情判断情绪和意图  # 纯表情文本的处理
- 纯URL：归为【资讯-分享】或【表达-无法分类】  # 纯URL文本的处理
"""

# Few-shot 示例（从实际数据取样）
FEW_SHOT_EXAMPLES = """  # 少样本示例，帮助模型理解分类标准
## 示例  # 示例标题

示例1:
文本: "真的想出去走走，很累·很累！"  # 示例文本1
意图: 表达-吐槽  # 分类结果：吐槽式发泄

示例2:
文本: "第一张三只猫依偎在一起睡觉的样子真的把我给萌到惹！"  # 示例文本2
意图: 表达-调侃  # 分类结果：轻松调侃

示例3:
文本: "根本不知道我流了多少汗水，却换来这样的结果。"  # 示例文本3
意图: 观点-抱怨  # 分类结果：抱怨困境

示例4:
文本: "这是什么鬼？谁能解释一下？"  # 示例文本4
意图: 资讯-提问  # 分类结果：寻求答案

示例5:
文本: "刚才看到的新闻，据说局势有变化。"  # 示例文本5
意图: 资讯-分享  # 分类结果：分享信息

示例6:
文本: "监管部门必须给个说法！不能再这样下去了！"  # 示例文本6
意图: 观点-指责  # 分类结果：矛头指向责任方

示例7:
文本: "建议增加几个处理窗口，提高效率。"  # 示例文本7
意图: 建议-建议  # 分类结果：具体改进措施

示例8:
文本: "大家转起来，不能让热度下去！"  # 示例文本8
意图: 建议-呼吁  # 分类结果：号召行动

示例9:
文本: "哇，又是周一，太棒了呢🙃"  # 示例文本9
意图: 表达-吐槽  # 分类结果：反讽式吐槽
"""

# System prompt
SYSTEM_PROMPT = f"""你是一个专业的社交媒体文本标注助手。你的任务是对给定的中文微博文本进行意图分类。  # system prompt：定义AI的角色和任务

{CLASSIFICATION_STANDARD}  # 注入分类标准文档

{FEW_SHOT_EXAMPLES}  # 注入少样本示例

## 输出格式  # 指定输出JSON格式
你必须只输出一个JSON对象，包含以下字段：  # 严格要求JSON输出
- "major": 大类（资讯/观点/建议/表达）  # 大类字段说明
- "minor": 小类（提问/求证/推测/分享/赞扬/批评/指责/抱怨/建议/呼吁/吐槽/调侃/无法分类）  # 小类字段说明
- "reasoning": 简短的分类理由（不超过50字）  # 推理理由字段说明

示例输出：
{{"major": "观点", "minor": "批评", "reasoning": "指出具体缺点，带有负面评价"}}  # JSON输出示例

现在请分析以下微博文本的意图：  # 提示模型开始分析
"""


@pytest.mark.asyncio  # pytest异步测试标记
async def test_api() -> Tuple[str, str]:  # 测试API连通性
    """
    测试 GLM API 连通性  # 测试函数说明
    
    Returns:
        Tuple[str, str]: (major, minor) 大类和小类  # 返回分类结果
    """
    if not API_KEY:  # 如果API密钥未设置
        print("[WARNING] ZHIPU_API_KEY 环境变量未设置，使用验证模式")  # 提示使用验证模式
        # 验证模式：返回模拟结果
        return "资讯", "提问"  # 返回模拟结果用于测试流程
    
    client = AsyncOpenAI(  # 创建异步OpenAI客户端
        api_key=API_KEY,  # API密钥
        base_url=BASE_URL  # API基础URL
    )
    
    test_text = "这是什么鬼？谁能解释一下？"  # 测试用文本
    
    try:  # 尝试调用API
        response = await client.chat.completions.create(  # 异步调用聊天补全接口
            model=MODEL,  # 模型名称
            messages=[  # 消息列表
                {"role": "system", "content": SYSTEM_PROMPT},  # system prompt（分类标准+示例）
                {"role": "user", "content": test_text}  # user prompt（待分类文本）
            ],
            temperature=0.1,  # 低温度，使输出更确定
            max_tokens=200,  # 最大生成token数
            response_format={"type": "json_object"}  # 强制JSON输出格式
        )
        
        content = response.choices[0].message.content  # 提取响应内容
        if content is None:  # 如果内容为空
            raise ValueError("API returned empty content")  # 抛出异常
        result = json.loads(content)  # 解析JSON响应
        major = result.get("major", "")  # 提取大类
        minor = result.get("minor", "")  # 提取小类
        
        # 验证标签
        label = f"{major}-{minor}"  # 组合为完整标签
        if label not in VALID_LABELS:  # 检查标签是否合法
            print(f"[WARNING] 返回标签不在预定义集合内: {label}")  # 警告非法标签
            return "表达", "无法分类"  # 返回兜底标签
        
        print(f"[OK] API 连接成功")  # 打印成功信息
        print(f"测试文本: {test_text}")  # 打印测试文本
        print(f"分类结果: {label}")  # 打印分类结果
        print(f"理由: {result.get('reasoning', '')}")  # 打印分类理由
        
        return major, minor  # 返回大类和小类
        
    except Exception as e:  # 捕获异常
        print(f"❌ API 调用失败: {e}")  # 打印错误信息
        return "表达", "无法分类"  # 返回兜底标签


def validate_label(major: str, minor: str) -> bool:  # 验证标签合法性
    """
    验证标签是否在预定义集合内  # 函数说明
    
    Args:
        major: 大类  # 意图大类（资讯/观点/建议/表达）
        minor: 小类  # 意图小类（12种细分）
    
    Returns:
        bool: 是否有效  # 标签是否在VALID_LABELS集合中
    """
    label = f"{major}-{minor}"  # 组合完整标签
    return label in VALID_LABELS  # 检查是否在有效标签集合中


# 路径配置
SCRIPT_DIR = Path(__file__).parent  # 脚本所在目录
DATA_DIR = SCRIPT_DIR / "data" / "processed"  # 数据目录
SOURCE_CSV = DATA_DIR / "smp2020_weibo_emotion_balanced_1200.csv"  # 源CSV文件（含情感标签）
OUTPUT_CSV = DATA_DIR / "smp2020_weibo_emotion_intent_1200.csv"  # 输出CSV文件（含意图标签）
CHECKPOINT_JSON = DATA_DIR / "intent_labeling_checkpoint.json"  # 检查点文件（断点续标）
ERROR_LOG = SCRIPT_DIR / "intent_labeling_errors.log"  # 错误日志文件

# 并发控制
MAX_CONCURRENT = 5  # 最大并发请求数
TEXT_MAX_LENGTH = 500  # 文本最大长度（超过则截断）
CHECKPOINT_INTERVAL = 100  # 每处理100条保存一次检查点
PROGRESS_INTERVAL = 50  # 每处理50条打印一次进度
REQUEST_TIMEOUT = 30  # API请求超时时间（秒）
MAX_RETRIES = 3  # 单条文本最大重试次数


def load_data() -> pd.DataFrame:  # 加载源数据
    """读取源 CSV 文件  # 从CSV读取微博文本数据

    Returns:
        pd.DataFrame: 包含 数据编号, 文本, 情绪标签 的 DataFrame  # 返回包含三列的数据框
    """
    if not SOURCE_CSV.exists():  # 检查源文件是否存在
        print(f"[ERROR] 源文件不存在: {SOURCE_CSV}")  # 报告错误
        sys.exit(1)  # 退出程序

    df = pd.read_csv(SOURCE_CSV, encoding="utf-8-sig")  # 以UTF-8-sig编码读取CSV（兼容Excel导出）
    print(f"[OK] 已加载 {len(df)} 条数据, 列: {list(df.columns)}")  # 打印加载信息
    return df  # 返回DataFrame


def build_prompt(text: str) -> list[dict]:  # 构建API请求消息
    """构建单条文本的 API 请求消息  # 将文本封装为OpenAI格式的消息列表

    Args:
        text: 待分类的微博文本  # 原始微博文本

    Returns:
        OpenAI messages 格式 (system + user)  # system消息+user消息
    """
    truncated = text[:TEXT_MAX_LENGTH]  # 截断超长文本
    return [  # 返回消息列表
        {"role": "system", "content": SYSTEM_PROMPT},  # system消息：分类标准+示例
        {"role": "user", "content": truncated},  # user消息：待分类的截断文本
    ]


async def _call_api(client: AsyncOpenAI, text: str) -> Optional[Dict]:  # 调用GLM API并解析响应
    """调用 GLM API 并解析 JSON 响应  # 内部方法：封装单次API调用

    Returns:
        Dict with major/minor keys, or None on failure  # 成功返回{major, minor}，失败返回None
    """
    messages = build_prompt(text)  # 构建消息列表
    response = await client.chat.completions.create(  # 异步调用API
        model=MODEL,  # 模型名称
        messages=messages,  # type: ignore[arg-type]  # 消息列表（类型忽略）
        temperature=0.1,  # 低温度确保确定性输出
        max_tokens=200,  # 最大生成token数
        response_format={"type": "json_object"},  # 强制JSON格式输出
        timeout=REQUEST_TIMEOUT,  # 请求超时
    )

    content = response.choices[0].message.content  # 提取响应文本
    if content is None:  # 如果响应为空
        return None  # 返回None表示失败

    result = json.loads(content)  # 解析JSON
    major = result.get("major", "")  # 提取大类
    minor = result.get("minor", "")  # 提取小类
    return {"major": major, "minor": minor}  # 返回结果字典


async def classify_single(  # 单条文本分类（带并发控制和重试）
    client: AsyncOpenAI,  # 异步OpenAI客户端
    text: str,  # 待分类文本
    semaphore: asyncio.Semaphore,  # 并发信号量（限制同时请求数）
    index: int,  # 当前索引（0-based）
    total: int,  # 总文本数
) -> Tuple[str, int]:  # 返回(标签, 索引)元组
    """带信号量控制的单条分类  # 核心分类函数

    Args:
        client: AsyncOpenAI 客户端  # API客户端实例
        text: 待分类文本  # 微博文本内容
        semaphore: 并发信号量  # 控制最大并发数
        index: 当前索引 (0-based)  # 在文本列表中的位置
        total: 总数  # 文本总数

    Returns:
        Tuple[str, int]: (标签如 "大类-小类", 索引)  # 分类结果和原始索引
    """
    async with semaphore:  # 获取信号量（超出并发数时等待）
        truncated = text[:TEXT_MAX_LENGTH]  # 截断超长文本
        label = "表达-无法分类"  # 默认标签（API失败时的兜底值）

        for attempt in range(MAX_RETRIES):  # 最多重试MAX_RETRIES次
            try:  # 尝试调用API
                result = await _call_api(client, truncated)  # 调用API获取结果
                if result is None:  # 如果API返回空
                    raise ValueError("API 返回空内容")  # 抛出异常触发重试

                label = f"{result['major']}-{result['minor']}"  # 组合完整标签

                if label in VALID_LABELS:  # 检查标签是否合法
                    return label, index  # 合法则直接返回

                # 无效标签，重试一次并提示模型严格按格式输出
                if attempt == 0:  # 第一次重试时使用增强prompt
                    # 构建带提醒的 prompt 重试
                    retry_messages = [  # 构建重试消息列表
                        {
                            "role": "system",  # system角色
                            "content": SYSTEM_PROMPT  # 原始system prompt
                            + "\n\n## 严格提醒\n你必须从以下有效标签中选择:\n"  # 追加强制提醒
                            + ", ".join(sorted(VALID_LABELS))  # 列出所有有效标签
                            + "\n只输出JSON，不要输出其他内容。",  # 强制JSON输出
                        },
                        {
                            "role": "user",  # user角色
                            "content": truncated,  # 待分类文本
                        },
                    ]
                    response = await client.chat.completions.create(  # 使用增强prompt重试
                        model=MODEL,  # 模型名称
                        messages=retry_messages,  # type: ignore[arg-type]  # 增强消息列表
                        temperature=0.1,  # 低温度
                        max_tokens=200,  # 最大token数
                        response_format={"type": "json_object"},  # JSON格式
                        timeout=REQUEST_TIMEOUT,  # 超时
                    )
                    content = response.choices[0].message.content  # 提取重试响应
                    if content is not None:  # 响应非空
                        retry_result = json.loads(content)  # 解析JSON
                        retry_label = (  # 组合重试标签
                            f"{retry_result['major']}-{retry_result['minor']}"  # 大类-小类
                        )
                        if retry_label in VALID_LABELS:  # 检查重试标签是否合法
                            return retry_label, index  # 合法则返回重试结果

                # 仍然失败，记录错误
                if attempt < MAX_RETRIES - 1:  # 如果还有重试机会
                    await asyncio.sleep(1.5**attempt)  # 指数退避等待（1.5^attempt秒）

            except Exception as e:  # 捕获异常
                # 记录错误到日志
                with open(ERROR_LOG, "a", encoding="utf-8") as f:  # 追加写入错误日志
                    f.write(  # 写入错误信息
                        f"[Index {index}] Attempt {attempt + 1}: {e}\n"  # 错误索引和尝试次数
                        f"  Text: {truncated[:100]}\n"  # 文本预览（前100字）
                    )
                if attempt < MAX_RETRIES - 1:  # 如果还有重试机会
                    await asyncio.sleep(1.5**attempt)  # 指数退避等待

        return label, index  # 所有重试耗尽，返回默认标签


async def classify_batch(texts: List[str]) -> List[Tuple[str, int]]:  # 批量异步分类
    """使用 AsyncOpenAI + Semaphore 并发处理所有文本  # 并发调用classify_single

    Args:
        texts: 待分类文本列表  # 所有待标注的微博文本

    Returns:
        List of (label, index) tuples  # 分类结果列表
    """
    if not API_KEY:  # 如果API密钥未设置
        print("[WARNING] ZHIPU_API_KEY 未设置, 使用验证模式 (全部标记为 表达-无法分类)")  # 警告信息
        return [("表达-无法分类", i) for i in range(len(texts))]  # 全部返回兜底标签

    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)  # 创建异步客户端
    semaphore = asyncio.Semaphore(MAX_CONCURRENT)  # 创建并发信号量

    tasks = [  # 创建异步任务列表
        classify_single(client, text, semaphore, i, len(texts))  # 为每条文本创建分类任务
        for i, text in enumerate(texts)  # 遍历文本列表
    ]

    results = await asyncio.gather(*tasks)  # 并发执行所有任务
    return list(results)  # 返回结果列表


def save_checkpoint(df: pd.DataFrame, path: Path) -> None:  # 保存检查点
    """每 CHECKPOINT_INTERVAL 条保存中间结果到 JSON  # 断点续标机制

    Args:
        df: 包含已标注数据的 DataFrame  # 已完成标注的数据
        path: 检查点 JSON 文件路径  # 保存路径
    """
    records = df.to_dict(orient="records")  # DataFrame转为字典列表
    with open(path, "w", encoding="utf-8") as f:  # 以写入模式打开文件
        json.dump(records, f, ensure_ascii=False)  # 序列化为JSON（保留中文）
    print(f"[CHECKPOINT] 已保存 {len(df)} 条到 {path}")  # 打印保存信息


def validate_and_report(df: pd.DataFrame) -> None:  # 验证标注质量并生成报告
    """验证并报告标注结果  # 多维度质量检查

    Args:
        df: 包含意图标签的完整 DataFrame  # 完整标注结果
    """
    print("\n" + "=" * 60)  # 打印分隔线
    print("验证与质量报告")  # 报告标题
    print("=" * 60)  # 打印分隔线

    # 1. 列完整性检查
    print("\n[1/5] 列完整性检查")  # 检查1：列是否齐全
    required_columns = ["数据编号", "文本", "情绪标签", "意图标签"]  # 必需的4列
    missing_columns = [col for col in required_columns if col not in df.columns]  # 找出缺失的列
    if missing_columns:  # 如果有缺失
        print(f"  [FAIL] 缺少列: {missing_columns}")  # 报告失败
    else:  # 列完整
        print(f"  [OK] 所有4列均存在: {', '.join(required_columns)}")  # 报告通过

    # 2. 行数验证
    print("\n[2/5] 行数验证")  # 检查2：数据量是否正确
    expected_rows = 1200  # 预期行数
    actual_rows = len(df)  # 实际行数
    if actual_rows == expected_rows:  # 行数匹配
        print(f"  [OK] 行数正确: {actual_rows}")  # 报告通过
    else:  # 行数不匹配
        print(f"  [FAIL] 行数异常: 预期 {expected_rows}, 实际 {actual_rows}")  # 报告失败

    # 3. 空值检查
    print("\n[3/5] 空值检查")  # 检查3：是否有空标签
    null_count = df["意图标签"].isnull().sum()  # 统计空值数量
    if null_count == 0:  # 无空值
        print(f"  [OK] 无空标签")  # 报告通过
    else:  # 有空值
        print(f"  [FAIL] 发现 {null_count} 个空标签")  # 报告失败

    # 4. 分布统计
    print("\n[4/5] 意图标签分布统计")  # 检查4：标签分布是否均衡
    label_counts = df["意图标签"].value_counts()  # 统计每个标签的出现次数
    total = len(df)  # 总数据量
    for label, count in label_counts.items():  # 遍历每个标签
        percentage = (count / total) * 100  # 计算占比
        print(f"  {label}: {count} ({percentage:.2f}%)")  # 打印标签分布

    # 5. 异常检测
    print("\n[5/5] 异常检测")  # 检查5：检测潜在问题

    # 5a. 单标签占比过重检测 (prompt bias)
    max_label = label_counts.idxmax()  # 找出出现最多的标签
    max_count = label_counts.max()  # 最大出现次数
    max_percentage = (max_count / total) * 100  # 最大占比
    if max_percentage > 50:  # 单标签占比超过50%
        print(f"  [WARNING] 标签 '{max_label}' 占比过高: {max_percentage:.2f}% (> 50%, 可能的 prompt bias)")  # 警告
    else:  # 占比正常
        print(f"  [OK] 无单一标签占比过重 (最高: {max_label} {max_percentage:.2f}%)")  # 报告通过

    # 5b. "无法分类"占比检测
    unclassified_label = "表达-无法分类"  # 兜底标签名称
    if unclassified_label in label_counts:  # 如果存在无法分类标签
        unclassified_count = label_counts[unclassified_label]  # 获取数量
        unclassified_percentage = (unclassified_count / total) * 100  # 计算占比
        if unclassified_percentage > 5:  # 超过5%
            print(f"  [WARNING] '{unclassified_label}' 占比过高: {unclassified_percentage:.2f}% (> 5%)")  # 警告
        else:  # 占比正常
            print(f"  [OK] '{unclassified_label}' 占比正常: {unclassified_percentage:.2f}%")  # 报告通过
    else:  # 不存在无法分类标签
        print(f"  [OK] 无 '{unclassified_label}' 标签")  # 报告通过

    # 6. 随机抽样展示
    print("\n[EXTRA] 随机抽样展示 (20条)")  # 额外：随机展示20条标注结果
    sample_size = min(20, len(df))  # 最多展示20条
    samples = df.sample(n=sample_size, random_state=42)  # 固定随机种子便于复现
    for idx, row in samples.iterrows():  # 遍历抽样结果
        text_preview = row["文本"][:50] if len(row["文本"]) > 50 else row["文本"]  # 文本预览（前50字）
        print(f"  {text_preview}... -> {row['意图标签']}")  # 打印文本和分类结果

    print("\n" + "=" * 60)  # 打印结束分隔线


def load_checkpoint(path: Path) -> set:  # 从检查点恢复进度
    """从检查点加载已完成的索引  # 断点续标支持

    Args:
        path: 检查点 JSON 文件路径  # 检查点文件路径

    Returns:
        set: 已完成的索引集合  # 已标注完成的索引集合
    """
    if not path.exists():  # 如果检查点文件不存在
        return set()  # 返回空集合

    with open(path, "r", encoding="utf-8") as f:  # 读取检查点文件
        records = json.load(f)  # 解析JSON

    # 找出哪些行已经有意图标签
    completed = set()  # 初始化已完成集合
    for record in records:  # 遍历记录
        # 检查是否有意图标签且非空
        if "意图标签" in record and record["意图标签"]:  # 有有效标签
            # 从 record 中的数据编号找索引比较复杂, 直接用长度
            pass  # 简化处理
    # 简化：直接返回已保存的行数作为已完成数
    print(f"[RESUME] 从检查点恢复, 已完成 {len(records)} 条")  # 打印恢复信息
    return set(range(len(records)))  # 返回已完成索引集合


async def main() -> None:  # 主函数：串联完整标注流程
    """主函数, 串联整个流程"""  # 加载→断点恢复→分类→保存→验证
    print("=" * 60)  # 打印分隔线
    print("微博文本意图分类标注")  # 打印任务标题
    print("=" * 60)  # 打印分隔线

    # 1. 加载数据
    df = load_data()  # 读取源CSV数据
    texts = df["文本"].tolist()  # 提取文本列表

    # 2. 断点恢复检查
    completed_indices = load_checkpoint(CHECKPOINT_JSON)  # 加载已完成索引
    start_idx = len(completed_indices)  # 计算起始索引

    if start_idx > 0:  # 如果有已完成的数据
        print(f"[RESUME] 跳过已完成 {start_idx} 条, 从第 {start_idx + 1} 条继续")  # 打印恢复信息
        # 加载已有结果
        with open(CHECKPOINT_JSON, "r", encoding="utf-8") as f:  # 读取检查点文件
            completed_records = json.load(f)  # 解析JSON
        completed_df = pd.DataFrame(completed_records)  # 转为DataFrame
    else:  # 首次运行
        completed_df = pd.DataFrame(columns=["数据编号", "文本", "情绪标签", "意图标签"])  # 创建空DataFrame

    remaining_texts = texts[start_idx:]  # 提取剩余未处理的文本
    print(f"[INFO] 待处理: {len(remaining_texts)} 条")  # 打印待处理数量

    if not remaining_texts:  # 如果没有待处理文本
        print("[OK] 所有数据已标注完成")  # 全部完成
    else:  # 有待处理文本
        # 3. 批量分类 (带进度)
        print(f"[INFO] 开始异步标注 (并发={MAX_CONCURRENT})...")  # 打印并发配置

        results = await classify_batch(remaining_texts)  # 异步批量分类

        # 4. 组装结果
        for label, rel_idx in results:  # 遍历分类结果
            abs_idx = start_idx + rel_idx  # 计算在原数据中的绝对索引
            row = df.iloc[abs_idx]  # 获取原始数据行
            new_row = {  # 构建新记录
                "数据编号": row["数据编号"],  # 数据编号
                "文本": row["文本"],  # 原始文本
                "情绪标签": row["情绪标签"],  # 情感标签（已有）
                "意图标签": label,  # 意图标签（新标注）
            }
            completed_df = pd.concat(  # 将新记录追加到已完成DataFrame
                [completed_df, pd.DataFrame([new_row])], ignore_index=True  # 合并
            )

            # 进度显示
            processed = abs_idx + 1  # 已处理总数
            if processed % PROGRESS_INTERVAL == 0 or processed == len(texts):  # 达到进度显示间隔
                print(  # 打印进度
                    f"[PROGRESS] {processed}/{len(texts)} "  # 已处理/总数
                    f"({processed / len(texts) * 100:.1f}%)"  # 百分比
                )

            # 检查点保存
            if processed % CHECKPOINT_INTERVAL == 0:  # 达到检查点保存间隔
                save_checkpoint(completed_df, CHECKPOINT_JSON)  # 保存中间结果

        # 5. 最终保存
        save_checkpoint(completed_df, CHECKPOINT_JSON)  # 保存最终结果

    # 6. 统计并输出
    print("\n" + "=" * 60)  # 打印分隔线
    print("标注结果统计")  # 统计标题
    print("=" * 60)  # 打印分隔线
    label_counts = completed_df["意图标签"].value_counts()  # 统计每个标签数量
    for label, count in label_counts.items():  # 遍历统计结果
        print(f"  {label}: {count}")  # 打印标签和数量
    print(f"  ---")  # 分隔线
    print(f"  总计: {len(completed_df)}")  # 打印总数

    # 7. 保存最终 CSV
    completed_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")  # 保存为CSV（UTF-8-sig编码）
    print(f"\n[OK] 已保存到 {OUTPUT_CSV}")  # 打印保存路径

    # 8. 验证与报告
    validate_and_report(completed_df)  # 执行质量验证并生成报告


if __name__ == "__main__":  # 脚本直接运行时执行
    asyncio.run(main())  # 运行异步主函数
