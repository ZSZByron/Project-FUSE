# 项目知识库

> 编写代码前务必先阅读本文件。

## 统一配置

- API 密钥存放在项目根目录 **`.env`**，通过 `python-dotenv` 加载，`os.getenv()` 读取
- **禁止硬编码 API Key** | **禁止提交 .env 到 Git** | 新增 API 时同步更新 `.env.example`

### 密钥索引

| 变量名 | 用途 |
|--------|------|
| `DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` | DeepSeek LLM 标注 |
| `ZHIPU_API_KEY` / `ZHIPU_BASE_URL` | 智谱 GLM 标注/增强/OCR |
| `HF_ENDPOINT` | HuggingFace 国内镜像 |

> 所有硬编码 Key 已迁移完毕（含 scripts/ 8个文件）。

---

## Agent 执行规则

### 规则1：模型训练与 LLM 调用 — 只写代码，人工运行

Agent 只负责编写训练和 API 调用代码，**由人工手动运行**。Agent 不得自行执行这些脚本。

### 规则2：跨会话状态维护

维护 `PROJECT_STATE.md`（项目根目录），每次会话结束前更新，新会话第一步读取。

### 规则3：文件迁移必须同步文档

迁移/重命名/删除文件时，同步更新 AGENTS.md 和 README.md 中所有引用路径。Git 提交前检查路径有效性。

### 规则4：数据版本 Git Tag 管理

数据集每次变更必须 `git tag -a data-vX.X -m "变更说明"`。

---

## 标签分类体系（`FUSE/src/shared/label_maps.json`）

### 情感

| 层级 | 类别 |
|------|------|
| 细粒度 (6) | angry, fear, happy, neutral, sad, surprise |
| 粗粒度 (3) | 正面(happy), 中性(neutral/surprise), 负面(angry/fear/sad) |

### 意图

| 层级 | 类别 |
|------|------|
| 细粒度 (13) | 观点-{指责/批评/抱怨/赞扬}、建议-{建议/呼吁}、资讯-{分享/推测/求证/提问}、表达-{抒发/吐槽/调侃} |
| 粗粒度 (4+1) | 投诉(0), 咨询(1), 建议(2), 表扬(3), 其它(-100 掩码) |

> `表达-抒发`/`表达-调侃` → 其它(-100，训练忽略)；`表达-吐槽` → 投诉

### 联合状态矩阵

`5意图 × 3情感 = 15 状态`（ID 0-14，行=意图，列=情感）。`投诉,负面`=2，`表扬,正面`=9。

关键数值：`num_emotions=3` | `num_intents=4`（训练不含其它）| `num_states=15` | `seed=42`

---

## 训练参数

> **两套参数，不要搞混：**
> - `4类掩码/configs/training_config.py` 的**默认值**（batch=16/lr=2e-5/patience=3）—— 这是 dataclass 默认值，文档参考用
> - `train.py` 实际运行时的**覆盖值**（如下表）—— 这是真实训练参数，来源：`docs/training_v6.2_20260702.log` + `trainer_state.pt`

| 参数 | config 默认值 | **实际训练值** |
|------|-------------|--------------|
| 模型 | `bert-base-chinese` | `bert-base-chinese` |
| batch_size | 16 | **24** |
| num_epochs | 20 | **60**（epoch 24 触发早停） |
| learning_rate | 2e-5 | **2.5e-5** |
| warmup | 100 steps | **ratio=0.06 (~432 steps)** |
| eval_steps | 30 | **60** |
| early_stopping_patience | 3 | **15** |
| min_delta | 0.001 | **0.0005** |
| 损失权重 | emotion: 0.5, intent: 0.5 | **emotion: 0.4, intent: 0.6** |
| label_smoothing | 0.1 | 0.1 |
| fp16 | False | **True** |
| weight_strategy | use_class_weight | **enos** |
| Dropout | BERT: 0.1, 分类头: 0.2 | BERT: 0.1, 分类头: 0.2 |
| checkpoint 选择 | — | **combined F1 (0.4×emo + 0.6×intent)** |

---

## LLM API 调用规范

> **复用已有模式，不得从零编写。** 参考：`FUSE/src/m3/intent_decomposer.py`（最完整）

```python
from openai import AsyncOpenAI
from dotenv import load_dotenv
import os

load_dotenv()
client = AsyncOpenAI(
    api_key=os.getenv("ZHIPU_API_KEY"),
    base_url=os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
)
response = await client.chat.completions.create(
    model="glm-4-flash",
    messages=[{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
    temperature=0.1, max_tokens=200,
    response_format={"type": "json_object"}
)
result = json.loads(response.choices[0].message.content)
```

通用规范：AsyncOpenAI | response_format=json_object | temperature=0.1-0.2 | timeout=30s | retry=3 | 并发=5-10
