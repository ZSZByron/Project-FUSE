# FUSE — 全链路架构与数据流摘要

> **目标**：用一份文档让读者在 5 分钟内理解整个系统。
> 自包含、无外部依赖。代码引用全部指向本仓库真实路径。

---

## 0. 一句话定位

FUSE 是一个**舆论情绪 × 意图识别 + 智能路由**系统：把"用户评论"作为输入，经过
**感知 → 认知 → 路由 → 响应** 四级管道，输出一个绑定具体客服策略的结构化响应。

**最关键的设计**：不是简单的"情感分类 + 模板回复"，而是把 **情感 × 意图** 组合成 **15 个联合状态**，
每个状态绑定差异化响应策略，能识别反讽（State 11：表扬+负面）、区分投诉强度、过滤自我域表达。

---

## 1. 全链路数据流（一张图看懂）

```
┌──────────────────────────────────────────────────────────────────────────┐
│                            用户输入文本                                   │
└───────────────────────────────────┬──────────────────────────────────────┘
                                    │
                                    ▼
                      ┌─────────────────────────┐
              Stage 0 │ 宪法防御 (Constitution)  │ ← src/m4/constitution.py
                      │   YAML 关键词拦截         │   src/shared/banned_keywords.yaml
                      │   命中即阻断返回          │
                      └────────────┬─────────────┘
                                   │ pass
                                   ▼
                      ┌─────────────────────────┐
              Stage 1 │ M1 感知层 (Perception)   │ ← src/m4/predictor.py
                      │   BERT 双头多任务模型    │   weights: models/model_7.3/
                      │   → prob_dict            │
                      │     { emotion: {...}     │
                      │       intent:  {...} }   │
                      └────────────┬─────────────┘
                                   │
                                   ▼
                      ┌─────────────────────────┐
              Stage 2 │ M3 认知层 (Cognition)    │ ← src/m3/pipeline.py
                      │   LLM 在线分解           │   src/m3/intent_decomposer.py
                      │   + 情绪趋势 + 风险标记   │   src/m3/emotion_trend_analyzer.py
                      │   → enriched_prob_dict   │
                      │   (45s 超时降级回退)      │
                      └────────────┬─────────────┘
                                   │
                                   ▼
                      ┌─────────────────────────┐
              Stage 3 │ M2 路由层 (Routing)      │ ← src/m2/state_matcher.py
                      │ ┌─ 第一层: 模糊消解 ──┐  │   src/m2/rule_engine.py
                      │ │  · 低置信度拦截     │  │   rules: src/shared/rules.yaml
                      │ │  · 反讽冲突检测     │  │
                      │ │  · 高危模糊拦截     │  │
                      │ │  · 自我域静默法则   │  │
                      │ └─────────────────────┘  │
                      │ ┌─ 第二层: 确定性绑定 ─┐  │
                      │ │  state_id ∈ [0..14]  │  │
                      │ │  → rule_id + prompt  │  │
                      │ └─────────────────────┘  │
                      └────────────┬─────────────┘
                                   │
                                   ▼
                      ┌─────────────────────────┐
              Stage 4 │ LLM 响应 + Guard        │ ← src/m4/llm_client.py
                      │   GLM-4-flash 生成      │   src/m4/response_guard.py
                      │   ResponseGuard 重扫    │
                      │   命中 → sanitize 脱敏  │
                      └────────────┬─────────────┘
                                   │
                                   ▼
                      ┌─────────────────────────┐
                      │ ResponseAdapter         │ ← src/m4/response_adapter.py
                      │ → 4 层嵌套 JSON         │
                      │   { perception          │
                      │     cognition           │
                      │     routing             │
                      │     response }          │
                      └─────────────────────────┘
```

---

## 2. 三个核心模块（如果只读三个文件，读这三个）

### 2.1 `FUSE/src/m4/orchestrator.py` — 核心编排逻辑

> **类比**：流水线的总调度。它本身不做任何业务，只负责按顺序调起 5 个 stage，
> 并处理超时、异常、归一化。

**关键方法**：`PipelineOrchestrator.analyze(text, session_id) -> Dict[str, Any]`

阅读路径（按代码顺序）：
1. **Stage 0** 宪法防御（行 108-128）→ 命中关键词立即返回 BlockedResponse
2. **Stage 1** M1 感知（行 130-144）→ 异步调 `predictor.predict(text)`，得 `prob_dict`
3. **Stage 2** M3 认知（行 146-178）→ 用 `asyncio.wait_for(timeout=45s)` 包裹，超时/异常降级
4. **Stage 3** M2 路由（行 180-206）→ `state_matcher.match(enriched)` 算出 state_id
5. **Stage 4** LLM 响应（行 208-234）→ 调用 + Guard 重扫 + 必要时 sanitize
6. 会话清理（行 236-245）→ 过期会话驱逐，防止内存泄漏

**值得关注的工程决策**：
- `route_confidence = max(emo)*0.5 + max(intent)*0.5`（行 193-196）—— 双任务概率混合
- M3 视为黑盒，只通过 `_normalize_m3_output()` 补齐缺字段（行 73-91）—— 模块解耦
- pipeline_steps 全程记录耗时（行 257）—— 自带可观测性

### 2.2 `FUSE/src/shared/label_maps.json` + `FUSE/src/shared/rules.yaml` — 15 状态契约

> **类比**：系统的"宪法"。任何状态变化都要通过这两份契约的约束。

**三层映射结构**（详见 README "标签体系" 章节）：

```
LLM 标注 (细粒度)          模型训练 (粗粒度)              联合状态
─────────────────────────────────────────────────────────────────
情感 6 类                   情感 3 类                      5×3 = 15 个 state_id
angry/fear/sad  → 负面(2)  正面(0)/中性(1)/负面(2)         (intent_id × 3 + emotion_id)
happy           → 正面(0)                                  投诉+正面 = 0
neutral/surprise→ 中性(1)                                 投诉+负面 = 2  ← 最常见
                                                          咨询+中性 = 4
意图 13 类                  意图 4 类有效 + 1 掩码          建议+负面 = 8
观点-{指责/批评/抱怨}→投诉(0) 投诉(0)                      表扬+正面 = 9
观点-赞扬          →表扬(3) 咨询(1)                       表扬+负面 = 11 ← 反讽
建议-{建议/呼吁}    →建议(2) 建议(2)                       其它+负面 = 14
资讯-{分享/...}    →咨询(1) 表扬(3)
表达-吐槽          →投诉(0) 其它(-100) ← 表达-{抒发/调侃}
表达-{抒发/调侃}   →其它(-100)
```

**`rules.yaml` 的契约**：每个 state_id 绑定 `strategy`（人类可读策略）+ `prompt_template`。
共 15 条规则 + 1 条 fallback，构成路由层 Stage 3 的输出。

### 2.3 `ARCHITECTURE_DATAFLOW_ALGORITHMS.md`（本文件）

> 自包含架构摘要，给读者快速建立全局认知。读完后建议按下列顺序深入：
>
> 1. `src/m4/orchestrator.py`（看流程怎么跑起来）
> 2. `src/m2/state_matcher.py`（看路由决策怎么做）
> 3. `src/m3/intent_decomposer.py`（看 LLM 怎么调用，最完整的 LLM 客户端范例）

---

## 3. 核心算法决策（Why，不是 How）

### 3.1 为什么是 15 状态而不是单维分类？

**痛点**：单一情感或意图无法精确定位客服策略。例如：

| 文本示例 | 单看意图 | 单看情感 | 联合状态 | 应有策略 |
|---------|---------|---------|---------|---------|
| "服务好，但是退款太慢" | 投诉 | 正面 | State 0 投诉+正面 | 认可 + 跟进问题 |
| "你们这破服务！" | 投诉 | 负面 | State 2 投诉+负面 | 紧急响应 + 道歉 |
| "夸你们响应快，结果还是坑" | 表扬 | 负面 | State 11 表扬+负面 | **可能反讽，谨慎核实** |

→ 15 状态让我们能识别反讽、区分投诉强度、识别"自我域"表达。

### 3.2 为什么 4 类掩码而非 5 类？

`其它` 类（表达-抒发/调侃，465 条，12.8%）LLM 标注准确率低（约 48%）。处理方案：

- **不丢弃**：保留样本，仍贡献情感 Loss
- **不参与意图**：`intent_id = -100`，PyTorch `CrossEntropyLoss(ignore_index=-100)` 自动跳过
- **效果**：避免噪声污染意图分类头，同时情感分类头仍能从这些样本学习

### 3.3 路由层为什么是两段式？

**第一段（模糊消解）**：识别"模型预测可能不可靠"的情况，主动拦截：
- 低置信度：`max(intent_prob) < 0.4` → 转人工
- 反讽冲突：`{正面, 投诉}` 或 `{负面, 表扬}` → 转人工核实
- 高危模糊：`{中性, 投诉}` → 优先升级处理
- 自我域：`表达-*` 标签 → 静默记录不干预

**第二段（确定性绑定）**：通过后的 prob_dict 直接映射到 state_id，绑定 rules.yaml 的 rule_id。
设计哲学：**先用启发式过滤掉不可靠输入，再用确定性规则保证可解释性**。

### 3.4 模型选择：BERT 双头 vs 单头多任务

```
bert-base-chinese (共享编码器, 103M 参数)
    ├── 情感头: pooler → Linear(768→768) → ReLU → Dropout(0.2) → Linear(768→3)
    └── 意图头: pooler → Linear(768→768) → ReLU → Dropout(0.2) → Linear(768→4)
```

- **共享编码器**：情感和意图共享底层语义表示（小数据集 2,528 条防过拟合）
- **双独立头**：避免任务间梯度干扰，可独立调整 loss 权重（实际 0.4 : 0.6，偏重意图）
- **checkpoint 选择**：combined F1 = 0.4×emo + 0.6×intent（不是单看任一头）

---

## 4. 关键性能指标（截至 2026-07-03 训练）

| 指标 | 数值 | 说明 |
|------|-----:|------|
| **Test Combined F1** | **0.731** | 0.4×emo + 0.6×intent，主指标 |
| Test Emotion F1 (macro) | 0.771 | 3 类粗粒度 |
| Test Intent F1 (macro) | 0.704 | 4 类有效 |
| Val Combined F1 (best) | 0.807 | epoch 9 |
| 早停 | epoch 24 | patience=15 |
| 训练样本 | 2,528 条 | 有效（不含掩码） |
| 训练耗时 | ~8 分钟 | GPU 单卡 |

> 过拟合观察：epoch 9 后 train_loss ↓ 但 val_loss ↑，剪刀差明显。
> 2,528 条对 103M 参数模型偏少，扩充数据是后续主方向。

---

## 5. 安全工程（多层防御）

| 防护层 | 实现 | 文件位置 |
|--------|------|---------|
| 输入拦截 | 宪法防御：YAML 敏感词，命中即阻断 | `src/m4/constitution.py` |
| PII 检测 | 手机/身份证/银行卡/邮箱正则 | `src/m4/response_guard.py` |
| PII 脱敏 | 手机号中间 4 位脱敏 | 同上 |
| Prompt 注入 | 用户输入 `{` → `{{` 转义 | `src/m4/prompt_builder.py` |
| 输出重扫 | LLM 响应二次扫描 | `src/m4/response_guard.py` |
| API 认证 | X-API-Key Header | `src/m4/api.py:48` |
| 熔断器 | 5 次连续失败 → 开启 | `src/m4/llm_client.py` |
| 超时降级 | Pipeline 45s / LLM 10s | `src/shared/m4_config.yaml` |

---

## 6. 部署：Docker 一键启动

```bash
# 1. 配置 API Key
cp .env.example .env
#   编辑 .env 填入 ZHIPU_API_KEY / DEEPSEEK_API_KEY

# 2. 构建并启动
docker compose up -d --build

# 3. 访问
#   User UI:  http://localhost:7860
#   Admin UI: http://localhost:7861
#   API:      http://localhost:8000/health
```

镜像包含 BERT 权重（~400MB），首次构建约 5-10 分钟。`docker compose down` 停止。

---

## 7. 阅读路径建议

| 时间预算 | 推荐顺序 |
|---------|---------|
| **5 分钟** | 本文件（你正在读的） |
| 15 分钟 | 本文件 → `src/m4/orchestrator.py` → `src/shared/rules.yaml` |
| 30 分钟 | 上面 + `src/m2/state_matcher.py` + `src/m3/intent_decomposer.py` |
| 1 小时+ | 全部 M4 + M2 + M3，加上 README 中的训练记录 |

---

## 8. 贡献边界

| 部分 | 贡献 |
|------|------|
| M1-M4 全部架构设计和实现 | 独立完成 |
| 15 状态联合矩阵 + 两段式模糊消解 | 独立设计 |
| 数据标注管线（25+ 脚本） | 独立编写 |
| LLM prompt + 安全防护层 + 单元测试 | 独立编写 |
| 预训练模型 | 复用开源：bert-base-chinese |
| 基础数据集 | 复用开源：SMP2017-ECDT, ChnSentiCorp |

---

*本文档为 FUSE 项目的自包含架构摘要。任何代码引用均指向本仓库真实路径。*
