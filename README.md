# FUSE — 舆论情绪意图识别系统（Demo）

> 基于 BERT 多任务学习的细粒度情感 × 意图联合识别与智能路由系统

---

## 📌 这是什么？

这是一个**舆论情绪 × 意图识别 + 智能路由**的演示系统：输入用户评论，
经过 **感知 → 认知 → 路由 → 响应** 四级管道，输出绑定具体客服策略的结构化响应。

**核心设计**：把 **情感 × 意图** 组合成 **15 个联合状态**（5 意图 × 3 情感），
每个状态绑定差异化响应策略，能识别反讽（State 11：表扬+负面）、区分投诉强度、过滤自我域表达。

---

## 🚀 一键启动（Docker）

> **Demo 分支默认 Mock 模式**——基于关键词的概率模拟，无需 BERT 权重，开箱即用。

```bash
# 1. 配置 API Key（可选；无 Key 时 LLM 调用会自动降级到模板响应）
cp .env.example .env

# 2. 构建并启动
docker compose up -d --build

# 3. 访问
#   User UI:  http://localhost:7860   ← 主要演示入口
#   Admin UI: http://localhost:7861
#   API:      http://localhost:8000/health

# 4. 停止
docker compose down
```

镜像体积 ~1GB（基于 python:3.10-slim），首次构建约 3-5 分钟。

---

## 📖 代码阅读指南（面试官 / 评审专用）

> 如果您只有 5 分钟，建议优先阅读以下 3 个文件（按推荐顺序）：

### 1. `ARCHITECTURE_DATAFLOW_ALGORITHMS.md`（5 分钟速览）

自包含的架构摘要，包含：
- 全链路数据流图（5 个 Stage：宪法防御 → 感知 → 认知 → 路由 → 响应）
- 三个核心模块定位
- 核心算法决策（Why，不是 How）
- 性能指标 + 安全工程 + 部署方式

**只读这一个文件，就能完整理解系统设计。**

### 2. `FUSE/src/m4/orchestrator.py`（核心编排逻辑）

`PipelineOrchestrator.analyze()` 是整个系统的中枢——
按 Stage 0 → 4 顺序调起宪法防御、感知、认知、路由、响应五层，
自带超时降级、归一化、耗时记录。

### 3. `FUSE/src/shared/label_maps.json` + `FUSE/src/shared/rules.yaml`（15 状态契约）

系统的"宪法"：5 意图 × 3 情感 = 15 个联合状态，每个状态绑定差异化的客服策略。
`rules.yaml` 是路由层 Stage 3 的决策表，15 条规则 + 1 条 fallback。

### 时间预算对照

| 时间 | 推荐阅读顺序 |
|------|-------------|
| **5 分钟** | ① 架构摘要 |
| 15 分钟 | ① → ② 编排逻辑 → ③ 契约 |
| 30 分钟+ | 上面 + `state_matcher.py`（路由） + `intent_decomposer.py`（LLM 调用范例） |

---

## 🏗 系统架构（四层管道）

``````
用户输入文本
    │
    ▼
┌─────────────────────────────────────────────────────┐
│ M4: PipelineOrchestrator                            │
│                                                     │
│  Stage 0: 宪法防御 (关键词拦截, 命中即阻断)         │
│      ↓                                              │
│  Stage 1: M1 感知层                                 │
│           Demo 模式: 关键词概率模拟                 │
│           完整版: BERT 双头 → prob_dict             │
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
``````

### API 接口

**请求**：
```json
POST /analyze
Headers: X-API-Key (可选，未配置则跳过鉴权)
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

## 🔒 安全工程

| 防护层 | 实现 |
|--------|------|
| 输入拦截 | 宪法防御：YAML 配置敏感词，命中即阻断 |
| PII 检测 | 手机号/身份证/银行卡/邮箱正则匹配 |
| PII 脱敏 | 手机号中间 4 位脱敏、邮箱保留前 2 字符 |
| Prompt 注入防护 | 用户输入大括号转义（`{` → `{{`） |
| 输出重扫 | LLM 响应二次扫描敏感词 |
| 熔断器 | 5 次连续失败 → 开启，60s 后半开重试 |
| 超时降级 | Pipeline 45s / LLM 10s |

---

## 🛠 本地启动（无需 Docker）

```bash
# 1. 安装依赖
pip install -r FUSE/requirements.txt

# 2. 配置（可选，无 Key 时降级运行）
cp .env.example .env

# 3. 启动 3 个服务（分别在 3 个终端）
cd FUSE
python -m uvicorn src.m4.api:app --host 127.0.0.1 --port 8000 --workers 1
python -m src.m4.user_ui      # 端口 7860
python -m src.m4.admin_ui     # 端口 7861
```

---

## 📁 项目结构

```
.
├── README.md                              ← 本文件
├── ARCHITECTURE_DATAFLOW_ALGORITHMS.md    ← 架构摘要（5分钟速读）
├── Dockerfile                             ← Docker 构建
├── docker-compose.yml                     ← 一键启动
├── .env.example                           ← API Key 模板
└── FUSE/
    ├── entrypoint.sh                      ← 容器入口
    ├── requirements.txt                   ← 依赖
    └── src/
        ├── m2/        # 路由层（state_matcher, rule_engine）
        ├── m3/        # 认知层（intent_decomposer, pipeline）
        ├── m4/        # 编排层 + API + UI
        └── shared/    # 配置契约（label_maps, rules.yaml）
```

---

## 🌱 完整版说明

本分支为**演示专用**（Demo），使用 Mock 模式简化部署。

完整项目（含训练管线、BERT 微调权重、数据集、单元测试）请参见 `v7.5` 分支：

```bash
git fetch && git checkout v7.5
```

| 特性 | Demo 分支（当前） | v7.5 完整版 |
|------|------------------|------------|
| 模型推理 | Mock（关键词模拟） | 真实 BERT 双头模型（F1=0.731） |
| 仓库体积 | ~10 MB | ~2 GB（含权重） |
| 数据管线 | 不含 | 25+ 标注/平衡脚本 |
| 单元测试 | 不含 | 695 行测试代码 |
| 训练记录 | 不含 | 完整训练日志 |

---

## 📜 License

MIT