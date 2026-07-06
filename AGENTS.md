# 项目知识库

> **AI Agent 编码须知**：本文件是项目的核心知识库。编写代码前务必先阅读本文件，避免重复犯错。

## 统一配置

所有 API 密钥统一存放在项目根目录 **`.env`** 文件中。
代码通过 `python-dotenv` 加载，`os.getenv()` 读取。

### 使用方法

```python
# 安装依赖（只需一次）
# pip install python-dotenv

# 在脚本入口加载
from dotenv import load_dotenv
load_dotenv()  # 自动读取项目根目录 .env

import os
api_key = os.getenv("DEEPSEEK_API_KEY")
```

---

## API 密钥索引

| 变量名 | 用途 | 使用位置 |
|--------|------|----------|
| `DEEPSEEK_API_KEY` | DeepSeek LLM，意图/情感标注 | `FUSE/test_api_response.py`、`test_deepseek_api.py` |
| `ZHIPU_API_KEY` | 智谱 GLM，意图标注/数据增强/GLM-OCR | `FUSE/label_intent.py`、`FUSE/llm_augment.py`、`FUSE/src/shared/ocr_client.py` |
| `ALIYUN_OCR_ACCESS_KEY_ID` | 阿里云 OCR（备选，待接入） | 待接入 |
| `ALIYUN_OCR_ACCESS_KEY_SECRET` | 阿里云 OCR（备选，待接入） | 待接入 |
| `BAIDU_TRANSLATE_API_KEY` | 百度翻译 | 待接入 |
| `BAIDU_TRANSLATE_APP_ID` | 百度翻译 | 待接入 |
| `BAIDU_TRANSLATE_SECRET_KEY` | 百度翻译 | 待接入 |
| `HF_ENDPOINT` | HuggingFace 国内镜像 | `FUSE/train.py` 等（已硬编码，建议迁移） |

---

## 安全规则

1. **`.env` 文件禁止提交到 Git**（已配置 `.gitignore`）
2. **禁止在代码中硬编码 API Key**，必须用 `os.getenv()` 读取
3. 新增 API 时，在 `.env` 和 `.env.example` 中同步添加
4. 分享项目时只给 `.env.example`，不给 `.env`

---

## 已知问题（待修复）

以下文件存在 **硬编码 API Key**，应迁移到 `.env`：

| 文件 | 问题 |
|------|------|
| `FUSE/slot_fill.py` | ✅ 已迁移：`os.getenv("ZHIPU_API_KEY")` |
| `FUSE/test_api_response.py` | ✅ 已迁移：`os.getenv("DEEPSEEK_API_KEY")` |
| `temp_api_test.py` | ✅ 已迁移 |
| `test_deepseek_api.py` | ✅ 已迁移 |
| `FUSE/train.py` 等 | ✅ 已迁移：`os.environ.setdefault('HF_ENDPOINT', ...)` |
| `FUSE/scripts/*.py` | ✅ 全部迁移（8个文件） |
| `FUSE/label_intent.py` | ✅ 已补充 `load_dotenv()` |
| `FUSE/llm_augment.py` | ✅ 已补充 `load_dotenv()` |
| `FUSE/scripts/llm_supplement.py` | ✅ 已补充 `load_dotenv()` |
| `FUSE/scripts/batch_label.py` | ✅ 已补充 `load_dotenv()` |
| `FUSE/scripts/deepseek_emotion_label.py` | ✅ 已补充 `load_dotenv()` |
| `FUSE/scripts/full_labeling.py` | ✅ 已补充 `load_dotenv()` |
| `final_verify.py` / `verify_fixes.py` | ✅ 已删除（过时验证脚本） |

---

## Agent 执行规则

### 规则1：模型训练与 LLM 调用 — 只写代码，人工运行

**所有涉及模型训练（train.py 等）和 LLM API 调用（标注、增强等）的代码，Agent 只负责编写，由人工手动运行。** Agent 不得自行执行这些脚本。

---

## 标签分类与映射（`FUSE/configs/label_maps.json`）

所有分类体系的唯一定义来源。路径：`H:\AI chat\FUSE\configs\label_maps.json`

### 情感分类（Emotion）

| 层级 | 类别 | 说明 |
|------|------|------|
| **细粒度** (6) | `angry`(0), `fear`(1), `happy`(2), `neutral`(3), `sad`(4), `surprise`(5) | 模型直接预测 |
| **粗粒度** (3) | `正面`(0), `中性`(1), `负面`(2) | 由细粒度映射得到 |

映射：`happy`→正面 | `angry`/`fear`/`sad`→负面 | `neutral`/`surprise`→中性

### 意图分类（Intent）

| 层级 | 类别 | 说明 |
|------|------|------|
| **细粒度** (13) | `观点-指责/批评/抱怨/赞扬`、`建议-建议/呼吁`、`资讯-分享/推测/求证/提问`、`表达-抒发/吐槽/调侃` | LLM 标注产出 |
| **粗粒度** (5) | `投诉`(0), `咨询`(1), `建议`(2), `表扬`(3), `其它`(4) | 模型训练用 4 类（不含「其它」） |

> **注意**：`表达-抒发` 和 `表达-调侃` 映射到 `其它`(ID=-100)，训练时被忽略（`-100` 是 PyTorch 忽略标签）。`表达-吐槽` 映射到 `投诉`。

### 联合状态矩阵（15 状态）

`5 意图 × 3 情感 = 15 个组合状态`（行=意图，列=情感），ID 0-14。示例：`投诉,负面`=2，`表扬,正面`=9。

### 关键数值

- `num_emotions`: 6 | `num_intents`: 4（训练不含「其它」）| `num_states`: 15
- `seed`: 42

---

## 训练参数（`FUSE/configs/training_config.py`）

> 编写训练相关代码时，直接引用 `TrainingConfig`，**不要重新定义参数**。

| 参数 | 值 | 说明 |
|------|-----|------|
| 模型 | `bert-base-chinese` | 哈工大中文 BERT |
| `batch_size` | **16** | 每设备批次大小 |
| `gradient_accumulation_steps` | 1 | 无梯度累积，有效批次 = 16 |
| `num_epochs` | 20 | 最大轮数（早断可提前终止） |
| `learning_rate` | 2e-5 | BERT 微调标准值 |
| `warmup_steps` | 100 | 线性预热 |
| `eval_steps` | **30** | 每 30 步验证一次 |
| `early_stopping_patience` | **3** | 连续 3 次验证无改善（min_delta=0.001）则早断 |
| `save_total_limit` | 3 | 最多保留 3 个检查点 |
| `max_seq_length` | 128 | 输入 token 长度上限 |
| `optimizer` / `scheduler` | `adamw` / `linear` | 标准配置 |
| 损失权重 | emotion: 0.5, intent: 0.5 | 多任务等权 |
| `label_smoothing` | 0.1 | 软化 one-hot 标签 |
| 类别平衡 | `use_class_weight=True` + `use_weighted_sampling=True` | 反频率加权 + WeightedRandomSampler |
| Dropout | BERT: 0.1, 分类头: 0.2 | |

> **用户备注**：用户提到「GPU 32个一批」，但代码实际 `batch_size=16`。如需修改请在 `training_config.py` 中改。

---

## LLM API 调用规范

> **所有 GLM/DeepSeek API 调用必须复用已有代码模式，不得从零编写。** 参考实现：`FUSE/label_intent.py`（最完整）。

### 通用规范

- 客户端：`AsyncOpenAI`（OpenAI 兼容接口）
- 响应格式：`response_format={"type": "json_object"}`（强制 JSON 输出）
- 解析方式：`json.loads(response.choices[0].message.content)`
- Temperature：0.1-0.2（分类任务用低温度）
- Max tokens：200（分类任务足够）
- 超时：30 秒 | 重试：最多 3 次 | 并发：5-10

### 智谱 GLM (Zhipu)

```python
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os

load_dotenv()
client = AsyncOpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
)
MODEL = "glm-4-flash"

response = await client.chat.completions.create(
    model=MODEL,
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text}
    ],
    temperature=0.1,
    max_tokens=200,
    response_format={"type": "json_object"}
)
result = json.loads(response.choices[0].message.content)
```

**参考文件**：`FUSE/label_intent.py`（含完整重试+并发控制）、`FUSE/llm_augment.py`、`FUSE/slot_fill.py`

### DeepSeek

```python
client = AsyncOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
)
MODEL = "deepseek-chat"  # 或 "deepseek-reasoner"

# 调用方式与 GLM 完全相同
```

**参考文件**：`FUSE/test_api_response.py`（基础）、`FUSE/scripts/batch_label.py`（5 轮投票+置信度高级模式）

### .env 需要的变量

```env
ZHIPU_API_KEY=<key>
ZHIPU_BASE_URL=https://open.bigmodel.cn/api/paas/v4
DEEPSEEK_API_KEY=<key>
DEEPSEEK_BASE_URL=https://api.deepseek.com
```
