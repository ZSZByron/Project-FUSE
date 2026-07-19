# FUSE — 舆论情绪意图识别系统

> 基于 BERT 多任务学习的细粒度情感 × 意图联合识别与智能路由系统

---

## 核心成果

| 指标 | 数值 |
|------|------|
| 最终数据集 | **3,625 条**（train 2,899 / val 363 / test 363） |
| 有效训练样本 | **2,528 条**（4 类意图，87.2%）；掩码样本 371 条（12.8%） |
| Test 意图 F1 | **0.704**（macro，363 条测试集） |
| Test 情感 F1 | **0.771**（macro，363 条测试集） |
| Test 联合 F1 | **0.731**（combined = 0.4×emo_f1 + 0.6×intent_f1） |
| Val 联合 F1 | **0.807**（best checkpoint，epoch 9，早停于 epoch 24） |
| 代码量 | **15,621 行** Python（81 文件），695 行单元测试 |
| 认知状态 | **15 状态联合矩阵**（5 意图 × 3 情感），每个状态绑定差异化响应策略 |

---

## 数据集统计（最终版本：06_4 类掩码）

### 数据划分

| 划分 | 样本数 | 占比 |
|------|--------|------|
| Train | **2,899** | **80.0%** |
| Val | **363** | **10.0%** |
| Test | **363** | **10.0%** |
| **合计** | **3,625** | 100% |

> 按 state_id 分层采样（random_state=42），稀有状态（n<5）全归训练集。

### 情感分布（3 类粗粒度）

| 情感 | Train | Val | Test | 合计 | 占比 |
|------|------:|----:|-----:|-----:|-----:|
| 正面 | 507 | 64 | 63 | **634** | **17.5%** |
| 中性 | 988 | 123 | 124 | **1,235** | **34.1%** |
| 负面 | 1,404 | 176 | 176 | **1,756** | **48.4%** |

> 情感 max/min = **2.77:1**

### 意图分布（4 类有效 + 1 类掩码）

| 意图 | Train | Val | Test | 合计 | 占比 |
|------|------:|----:|-----:|-----:|-----:|
| 投诉 | 973 | 121 | 123 | **1,217** | **33.6%** |
| 咨询 | 980 | 123 | 122 | **1,225** | **33.8%** |
| 建议 | 342 | 43 | 42 | **427** | **11.8%** |
| 表扬 | 233 | 29 | 29 | **291** | **8.0%** |
| 其它(掩码 -100) | 371 | 47 | 47 | **465** | **12.8%** |

> 意图（有效 4 类）max/min = **4.21:1**

### 15 状态分布

| State ID | 意图+情感 | 合计 | 占比 |
|----------|----------|-----:|-----:|
| 0 | 投诉+正面 | 120 | 3.3% |
| 1 | 投诉+中性 | 334 | 9.2% |
| 2 | **投诉+负面** | **763** | **21.0%** |
| 3 | 咨询+正面 | 167 | 4.6% |
| 4 | 咨询+中性 | 540 | 14.9% |
| 5 | 咨询+负面 | 518 | 14.3% |
| 6 | 建议+正面 | 98 | 2.7% |
| 7 | 建议+中性 | 142 | 3.9% |
| 8 | 建议+负面 | 187 | 5.2% |
| 9 | 表扬+正面 | 120 | 3.3% |
| 10 | 表扬+中性 | 81 | 2.2% |
| 11 | 表扬+负面 | 90 | 2.5% |
| 12 | 其它+正面 | 129 | 3.6% |
| 13 | 其它+中性 | 138 | 3.8% |
| 14 | 其它+负面 | 198 | 5.5% |

> 最大状态（投诉+负面）763 条 vs 最小状态（表扬+中性）81 条

---

## 数据流水线（6 步）

```
00_raw              SMP2017 (31 类意图, 200 条种子) + ChnSentiCorp (情感种子)
    ↓
01_labeled          DeepSeek LLM 标注 → 4,582 条 (13 细粒度意图 × 6 情感)
    ↓
05_balanced_v6.2    欠采样平衡 → 3,625 条 (max/min ≤ 3:1)
    ↓
06_4类掩码          「其它」类 → intent_id=-100 掩码 (465 条)
                    保留 4 类有效意图 + 3 类粗粒度情感
                    按 state_id 分层划分 → train 2,899 / val 363 / test 363
                    ← 模型训练的最终输入
```

---

## 标签体系

### 三层映射结构

```
细粒度 (LLM 标注)              粗粒度 (模型训练)              联合状态
─────────────────────────────────────────────────────────────────────
情感 6 类                       情感 3 类                      5 × 3 = 15 状态
angry   ─┐                     正面 (0)                       state_matrix:
fear    ─┼→ 负面 (2)           中性 (1)                          投诉+正面 = 0
sad     ─┘                     负面 (2)                          投诉+负面 = 2
happy   ──→ 正面 (0)                                             咨询+中性 = 4
neutral ─┐                                                       建议+负面 = 8
surprise─┼→ 中性 (1)           意图 4 类(有效)                   表扬+正面 = 9
        ─┘                     投诉 (0)                          表扬+负面 = 11
                               咨询 (1)                          ...
意图 13 类                      建议 (2)                          其它+负面 = 14
观点-{指责/批评/抱怨} →投诉(0)  表扬 (3)
观点-赞扬          →表扬(3)
建议-{建议/呼吁}    →建议(2)    意图 1 类(掩码 -100)
资讯-{分享/推测/    →咨询(1)    其它 (-100) ← 表达-抒发, 表达-调侃
     求证/提问}                (不参与意图 Loss, 仍参与情感 Loss)
表达-吐槽          →投诉(0)
表达-{抒发/调侃}   →其它(-100)
```

---

## 模型架构

### BERT 双头多任务

```
bert-base-chinese (共享编码器, 103M 参数, 词表 21,128)
    ├── 情感分类头: pooler_output → Linear(768→768) → ReLU → Dropout(0.2) → Linear(768→3)
    └── 意图分类头: pooler_output → Linear(768→768) → ReLU → Dropout(0.2) → Linear(768→4)
```

### 训练配置

> 以下为 2026-07-02 实际训练运行参数（来源：`docs/training_v6.2_20260702.log` + `trainer_state.pt`）。

| 参数 | 值 |
|------|-----|
| Batch size | 24 |
| Max epochs | 60（实际 epoch 24 触发早停） |
| Learning rate | 2.5e-5 |
| Optimizer | AdamW（weight_decay=0.01） |
| Scheduler | Linear warmup（warmup_ratio=0.06, ~432 steps） |
| Max seq length | 128 |
| Loss | CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1) |
| 损失权重 | emotion: 0.4, intent: 0.6 |
| Dropout | BERT: 0.1, 分类头: 0.2 |
| FP16 | True（混合精度训练） |
| 类别权重 | emotion: [1.14, 1.34, 1.0], intent: [1.0, 1.19, 2.11, 1.81] |
| Checkpoint 选择 | combined F1 (0.4×emo_f1 + 0.6×intent_f1) |
| Early stopping | patience=15, min_delta=0.0005 |
| GPU 占用 | ~1.17 GB/batch |
| 训练耗时 | ~8 分钟（25 epochs，含 test 评估） |

---

## 系统架构（四层管道）

```
用户输入文本
    │
    ▼
┌─────────────────────────────────────────────────────┐
│ M4: PipelineOrchestrator                            │
│                                                     │
│  Stage 0: 宪法防御 (关键词拦截, 命中即阻断)          │
│      ↓                                              │
│  Stage 1: M1 感知层 (BERT 双头 → prob_dict)         │
│      ↓                                              │
│  Stage 2: M3 认知层 (LLM 情绪趋势 + 意图分解)        │
│      ↓ enriched_prob_dict                           │
│  Stage 3: M2 路由层                                 │
│           第一层: 模糊消解拦截                        │
│             · 低置信度拦截 (intent_max < 0.4)       │
│             · 反讽冲突 ({正面,投诉},{负面,表扬})     │
│             · 高危模糊 ({中性,投诉})                │
│             · 自我域 (表达-* → 静默法则)             │
│           第二层: 确定性法则绑定 → 15 state_id       │
│      ↓ rule_id + prompt                             │
│  Stage 4: LLM 响应 (GLM 生成 + Guard 安全检查)       │
│      ↓                                              │
│  ResponseAdapter → 4 层嵌套 JSON                    │
└─────────────────────────────────────────────────────┘
```

### API 接口

**请求**：
```json
POST /analyze
Headers: X-API-Key (可选)
{ "text": "用户输入文本", "session_id": "会话ID" }
```

**响应**（4 层嵌套）：
```json
{
    "perception":  { "emotion": {...}, "intent": {...} },
    "cognition":   { "emotion_trend": "...", "risk_flags": [...], "intent_sub": [...] },
    "routing":     { "route": "direct", "rule_id": 2, "rule_desc": "..." },
    "response":    { "llm_response": "...", "guard_passed": true }
}
```

---

## 安全工程

| 防护层 | 实现 |
|--------|------|
| 输入拦截 | 宪法防御：YAML 配置敏感词，命中即阻断 |
| PII 检测 | 手机号/身份证/银行卡/邮箱正则匹配 |
| PII 脱敏 | 手机号中间 4 位脱敏、邮箱保留前 2 字符 |
| Prompt 注入防护 | 用户输入大括号转义（`{` → `{{`） |
| 输出重扫 | LLM 响应二次扫描敏感词 |
| API 认证 | X-API-Key Header |
| 熔断器 | 5 次连续失败 → 开启，60s 后半开重试 |
| 超时降级 | Pipeline 45s / LLM 10s |

---

## 技术栈

| 层级 | 技术 |
|------|------|
| 预训练模型 | BERT-base-chinese（哈工大讯飞，103M 参数） |
| 深度学习 | PyTorch + HuggingFace Transformers |
| API 服务 | FastAPI + Uvicorn（workers=1） |
| LLM | 智谱 GLM-4-flash（主）/ GLM-4-air（备）; DeepSeek-chat（标注） |
| UI | Gradio（User UI :7860 + Admin UI :7861） |
| 配置 | YAML + JSON |
| 依赖 | torch>=2.0, transformers>=4.30, scikit-learn>=1.0, tqdm, tensorboard, python-dotenv |

---

## 项目结构

```
FUSE/
├── src/
│   ├── m1/              # 感知层（BERT 模型 + 数据集）
│   ├── m2/              # 路由层（状态匹配器 + 规则引擎）
│   ├── m3/              # 认知层（意图分解 + 情绪趋势 + 上下文管理）
│   ├── m4/              # 编排层（API + 安全 + LLM 客户端 + UI）
│   └── shared/          # 共享配置（label_maps, rules, routing_config, YAML）
├── scripts/             # 数据管线（25+ 脚本：标注/平衡/校准）
├── data/                # 标注数据（中间产物 + 报告）
├── models/              # 训练检查点（model_7.3）
├── tests/               # 单元测试（695 行）
├── docs/                # 文档
├── 4类掩码/             # 最终训练版本
│   ├── src/             #   model.py, dataset.py
│   ├── configs/         #   training_config.py, label_maps.json
│   ├── data/            #   train.jsonl / val.jsonl / test.jsonl
│   ├── train.py         #   训练脚本
│   └── evaluate_test.py #   测试集评估脚本
└── start_demo.ps1       # 一键启动脚本
```

---

## 快速开始

### 安装

```bash
pip install torch>=2.0.0 transformers>=4.30.0 scikit-learn>=1.0.0 \
            tqdm>=4.60.0 tensorboard>=2.10.0 python-dotenv>=1.0.0
```

### 配置

```bash
# .env 文件
ZHIPU_API_KEY=your_key
ZHIPU_BASE_URL=https://open.bigmodel.cn/api/paas/v4
DEEPSEEK_API_KEY=your_key
```

### 启动

#### 方式一：本地启动（PowerShell）

```bash
# 一键启动 3 个服务（API + User UI + Admin UI）
pwsh FUSE/start_demo.ps1

# API:   http://127.0.0.1:8000/health
# User:  http://127.0.0.1:7860
# Admin: http://127.0.0.1:7861
```

#### 方式二：Docker 一键部署（推荐用于演示 / 评审）

> 镜像内含 BERT 微调权重，无需联网下模型；只需提供 `.env` 即可启动。

```bash
# 1. 配置 API Key
cp .env.example .env
#   编辑 .env 填入 ZHIPU_API_KEY / DEEPSEEK_API_KEY

# 2. 构建并后台启动
docker compose up -d --build

# 3. 访问（默认绑定 localhost）
#   User UI:  http://localhost:7860
#   Admin UI: http://localhost:7861
#   API:      http://localhost:8000/health

# 4. 停止 / 查看日志
docker compose down
docker compose logs -f fuse
```

**部署文件清单**：

| 文件 | 作用 |
|------|------|
| `Dockerfile` | 镜像构建（python:3.10-slim + 模型权重 COPY） |
| `docker-compose.yml` | 端口映射 + .env 注入 + 健康检查 |
| `FUSE/entrypoint.sh` | 同容器内启动 3 个服务 |
| `FUSE/requirements.txt` | 运行时依赖 |
| `FUSE/.dockerignore` | 排除训练数据 / 缓存 |

**环境变量**：

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `SERVER_NAME` | `0.0.0.0`（容器）/ `127.0.0.1`（本地） | 服务绑定地址 |
| `API_PORT` | `8000` | FastAPI 端口 |
| `USER_UI_PORT` | `7860` | User UI 端口 |
| `ADMIN_UI_PORT` | `7861` | Admin UI 端口 |
| `ZHIPU_API_KEY` | — | 智谱 GLM API Key（必填） |
| `M4_API_KEY` | 空（开发模式跳过鉴权） | API 鉴权 Key |

### 训练

```bash
cd FUSE/4类掩码
python train.py
```

---

## 关键设计决策

### 为什么设计 15 个状态？

单一情感或意图无法精确定位客服策略。例如「投诉+正面」是"认可但有问题"，「投诉+负面」是"强烈不满需紧急处理"——响应策略完全不同。15 状态让我们能检测反讽（State 11：表扬+负面）、区分投诉强度、识别自我域表达。

### 为什么用 4 类掩码而非 5 类？

「其它」类（表达-抒发/调侃）共 465 条样本（12.8%），标注质量不稳定。通过 -100 掩码，这些样本仍贡献情感 Loss，但不参与意图 Loss，避免噪声影响意图分类头。有效 4 类 3,160 条样本参与双任务联合训练。

### 为什么选粗粒度（3+4 类）而非细粒度（6+13 类）？

LLM 标注的细粒度准确率约 48%，直接训练引入过多噪声。粗粒度标签更稳定，细粒度由 M3 认知层用 LLM 在线分解（intent_decomposer + emotion_trend_analyzer）。

---

## 训练记录

> 完整训练日志：`docs/training_v6.2_20260702.log`（2026-07-02 23:58 ~ 2026-07-03 00:07）

### 训练曲线（epoch 0-24，早停于 epoch 24）

| Epoch | Train Loss | Val Loss | Val Combined F1 | Val Emo F1 | Val Intent F1 | 备注 |
|-------|-----------:|---------:|----------------:|-----------:|--------------:|------|
| 0 | 1.2383 | 1.0718 | 0.3581 | 0.4099 | 0.3235 | |
| 1 | 1.0095 | 0.8427 | 0.6938 | 0.6513 | 0.7221 | |
| 3 | 0.6359 | 0.6804 | 0.7740 | 0.7126 | 0.8149 | |
| 5 | 0.4650 | 0.7927 | 0.7631 | 0.7372 | 0.7804 | |
| **9** | **0.3703** | **0.7301** | **0.8071** | **0.7421** | **0.8504** | **← Best checkpoint (model_7.3)** |
| 14 | 0.3548 | 0.7742 | 0.7818 | 0.7529 | 0.8011 | train↓ val↑，开始过拟合 |
| 19 | 0.3513 | 0.7718 | 0.7846 | 0.7652 | 0.7975 | |
| 24 | 0.3493 | 0.8416 | 0.7695 | 0.7651 | 0.7724 | 早停触发 (best_f1=0.8071) |

### 测试集最终评估（363 条）

| 指标 | 值 |
|------|---:|
| Test Loss | 0.9289 |
| Combined F1 | **0.7309** |
| Emotion Accuracy | 0.7906 |
| Emotion F1 (macro) | **0.7707** |
| Intent Accuracy | 0.7627 |
| Intent F1 (macro) | **0.7044** |

> 过拟合观察：epoch 9 后 train_loss 持续下降（0.370→0.349）但 val_loss 上升（0.730→0.842），剪刀差明显。2,528 条有效训练样本对 103M 参数模型偏少，后续可通过扩充数据改善泛化。

---

## 文档索引

| 文档 | 内容 |
|------|------|
| `docs/training_v6.2_20260702.log` | **完整训练日志**（25 epochs + test 评估，真实数据） |
| `docs/TRAINING_TEST_REPORT.md` | 训练数据读取测试报告（冒烟测试） |
| `docs/CLASS_WEIGHT_AND_GPU_OPTIMIZATION_GUIDE.md` | 类别不平衡与 GPU 优化指南（865 行） |
| `docs/final_distribution.md` | 最终数据分布报告 |
| `AGENTS.md` | 项目知识库（API 管理 / 标签体系 / 训练参数） |
| **`ARCHITECTURE_DATAFLOW_ALGORITHMS.md`** | **全链路架构图与数据流摘要（自包含，5 分钟可读完）** |

---

## 代码阅读指南（面试官 / 评审专用）

> 如果您只有 5 分钟，建议优先阅读以下 3 个文件（按推荐顺序）：

### 1. `ARCHITECTURE_DATAFLOW_ALGORITHMS.md`（5 分钟速览）

自包含的架构摘要，包含：
- 全链路数据流图（5 个 Stage）
- 三个核心模块定位
- 核心算法决策（Why，不是 How）
- 性能指标 + 安全工程 + 部署方式

**只读这一个文件，就能完整理解系统设计。**

### 2. `FUSE/src/m4/orchestrator.py`（核心编排逻辑）

`PipelineOrchestrator.analyze()` 方法是整个系统的中枢——
按 Stage 0 → 4 顺序调起宪法防御、感知、认知、路由、响应五层，
自带超时降级、归一化、耗时记录。

### 3. `FUSE/src/shared/label_maps.json` + `FUSE/src/shared/rules.yaml`（15 状态契约）

系统的"宪法"：5 意图 × 3 情感 = 15 个联合状态，每个状态绑定差异化的客服策略。
`rules.yaml` 是路由层 Stage 3 的决策表。

### 时间预算对照

| 时间 | 推荐阅读顺序 |
|------|-------------|
| 5 分钟 | ① 架构摘要 |
| 15 分钟 | ① → ② 编排逻辑 → ③ 契约 |
| 30 分钟+ | 上面 + `state_matcher.py`（路由） + `intent_decomposer.py`（LLM 调用范例） |

---

## 贡献边界

| 部分 | 贡献 |
|------|------|
| M1-M4 全部架构设计和实现 | 独立完成 |
| 15 状态联合矩阵 + 两段式模糊消解 | 独立设计 |
| 数据标注管线（25+ 脚本） | 独立编写 |
| LLM prompt + 安全防护层 + 单元测试 | 独立编写 |
| 预训练模型 | 复用开源：bert-base-chinese |
| 基础数据集 | 复用开源：SMP2017-ECDT, ChnSentiCorp, SMP2020-EWECT |

---

## License

MIT
