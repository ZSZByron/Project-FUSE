# 🚀 项目宪法 v4.0630：三段式因果路由 + 认知富化驱动的舆情治理架构

> **注意**: 本文件应放置于 `H:\AI chat\main\plan\plan v4.0630.md`。
> 由于写作工具限制，暂存于 `.sisyphus/plans/`，请手动移动或复制到 `main\plan\` 目录。

📋 目录
一、设计原则
二、架构设计（v4 更新：新增 M3 认知层）
三、里程碑与进度（v4 更新：M1-M3 已完成）
四、执行策略（v4 更新：M3 任务分解 + M4 计划）
五、附录：代码实现细节

---

## 一、设计原则

### 核心哲学
"融合"就是把A的输出变成B的输入，但不再是扁平的拼接，而是"问题态"对"法则库"的精准触发。
感知层不追求全知全能，而是锁定高置信边界；模糊与无关态，交由路由层的确定性规则拦截。
**v4 新增**：认知层在感知与路由之间注入多轮上下文信号，用"记忆+趋势"富化单轮感知的盲区。
用最硬核的工程视角，完成端到端的舆情治理Demo。

### 核心宪法（三大共识 + v4 认知共识）

**绝不盲目生成**
- 禁止LLM直接面对原始评论
- 必须经过"感知+认知+路由"的因果链路过滤
- 每一层都有明确的职责边界

**两段式路由（强化版）→ v4 演进为三段式**
- 第零段（v4新增）：认知富化 — 多轮历史追踪 + 情感趋势 + 意图分解（M3）
- 第一段：消解模糊（低置信度拦截/主体相关性/反讽验证）
- 第二段：绑定确定性策略（法则编号映射）
- 状态机从非确定性概率跳转到确定性业务节点

**接口占位，LLM代工**
- 架构按工业级最高标准设计（预留专项小模型接口）
- MVP阶段用LLM Prompt模拟实现
- v4新增：认知层的 IntentDecomposer 和 EmotionTrendAnalyzer 均为 LLM 代工，预留小模型接口

### 认知层设计共识（v4 新增红线）
- M3 是非破坏性富化层：异常时返回原始 prob_dict，绝不阻断 M1→M2 管道
- M3 不承担 logits→prob 转换职责，只接收已转换的 prob_dict
- M3 只能 ADD 字段到 prob_dict，不能修改 emotion/intent 现有结构
- 趋势检测算法统一收敛到 trend.py，避免 T4/T6 算法漂移
- label_maps.json 是唯一标签映射真相来源，M3 不硬编码任何标签

### 项目底线
- 只做"4核心意图+情感"双头MTL（投诉/咨询/建议/表扬 + 情感）
- 训练时采用 -100 掩码剔除"其它"类干扰，保全核心4类F1
- 只走OpenAI兼容格式API
- 只看联合状态（问题态）走两段式状态机路由
- 如果因果/解耦逻辑导致模型崩溃，立刻退回v2.5的0.5/0.5静态Loss保命

### 数据策略（v3.6 确认，已执行）
- ❌ 废弃：SMP2017-ECDT（任务型对话意图，与业务目标不匹配）
- ❌ 废弃：LLM伪标注方案（不可控的幻觉风险）
- ✅ 采用：SMP2020-EWECT微博情感数据集 + 人工标注舆情意图
- ✅ 新增：LLM靶向同义改写（仅针对建议/表扬长尾类扩容，规避伪标风险）
- 理由：用硬核人工+合规改写保障数据与"舆情治理"业务目标的绝对对齐

### 业务规则共识（v3.6 红线，v4 确认）
- 其它 = 和甲方主体无关的意图
- 投诉 = 必须与甲方产品/主体相关（无关则归为其它）
- 吐槽 = 针对甲方的吐槽映射为投诉
- 复合诉求 = 意图优先（如：带情绪的提问 = 咨询-负面）
- 反讽 = 表扬-负面 或 投诉-正面（MVP阶段硬编码，后期切小模型）

---

## 二、架构设计

### 2.1 四条设计律（代码质量原则）+ v4 第五律

经过M1/M2/M3代码审查与4-LLM联合审查，应用五条设计律：

| 设计律 | 含义 | 应用场景 | 状态 |
|--------|------|----------|------|
| 律一：模块只对自己的域负责 | 每个模块只管理单一职责，避免上帝类 | Router.route() 拆分为管道编排 | ✅ 已执行 |
| 律二：可学习的必须是参数 | 硬编码的阈值和规则必须外部化为可配置参数 | StateMatcher阈值外部化到YAML | ✅ 已执行 |
| 律三：创造条件，而不是施加指令 | 业务规则应该外部化，通过配置"创造条件" | 法则库外部化到rules.yaml | ✅ 已执行 |
| 律四：把复杂性推给训练，把简单性留给推理 | 推理路径极简，训练复杂度外移 | MTL意图头改为4分类，-100掩码 | ✅ 已执行 |
| **律五（v4新增）：算法单一收敛** | 共享算法必须收敛到单一源文件，禁止复制粘贴 | trend.py 统一趋势检测算法 | ✅ 已执行 |

### 2.2 重构目标与收益（已完成的 M1/M2 重构 + v4 新增 M3）

| 重构位置 | 问题 | 解决方案 | 预期收益 | 状态 |
|----------|------|----------|----------|------|
| MTLBertModel | 5分类意图F1崩溃 | 意图头改为4分类；-100掩码 | 核心4类F1保70%+ | ✅ |
| MTLBertModel.forward() | 混合推理和损失计算 | 拆分为纯推理 forward() + 独立 compute_loss() | 推理/训练职责分明 | ✅ |
| StateMatcher | 缺乏对低置信度的拦截 | 增加 other_threshold | 架构级接管模糊态 | ✅ |
| Router.route() | 上帝类：7个域揉在一个方法 | 管道模式拆分 + PipelineContext | 架构清晰度+50% | ✅ |
| 法则库 | 15条法则硬编码 | 外部化到 rules.yaml + 独立 RuleEngine | 业务规则热更新 | ✅ |
| SarcasmClassifier | 阈值 0.5 硬编码 | 外部化到 routing_config.yaml | 统一配置管理 | ✅ |
| **M3 认知层（v4新增）** | 单轮感知缺乏上下文，无趋势信号 | M1→M3→M2 管道插入认知富化层 | 多轮上下文+情感趋势+意图分解 | ✅ |
| **trend.py（v4新增）** | T4/T6 趋势算法重复会导致漂移 | 共享趋势算法收敛到 trend.py | 算法单一真相源 | ✅ |
| **TypedDict 契约（v4新增）** | prob_dict 形状脆弱，无类型保护 | ProbDict/SubIntent TypedDict | 类型安全，IDE补全 | ✅ |

### 2.3 重构后的架构分层（v4 更新：三段式 M1→M3→M2）

```
┌─────────────────────────────────────────────────────────────┐
│ PipelineContext (TypedDict, total=False)                     │
│ (数据载体：text → prob_dict → enriched_prob_dict            │
│   → route → rule_id → prompt)                                │
└─────────────────────────────────────────────────────────────┘
↓
┌──────────────────────────────────────────────────────────────┐
│ M1 感知层 (DONE ✅)                                          │
│  MTLPredictor.predict() → 4意图概率 + 3情绪概率              │
│  输出: prob_dict = {"emotion": {正面/中性/负面},             │
│                     "intent": {投诉/咨询/建议/表扬}}          │
└──────────────────────────────────────────────────────────────┘
↓ prob_dict
┌──────────────────────────────────────────────────────────────┐
│ M3 认知层 (DONE ✅) [v4 新增]                                │
│  CognitivePipeline.process(prob_dict, text, session_id)     │
│                                                              │
│  ┌─ ContextEnricher (模块1) ──────────────────────────────┐ │
│  │ DialogHistory (内存, 滑动窗口 window_size=10)           │ │
│  │ DialogTurn 累积 (turn_id, text, prob_dict, coarse_*)    │ │
│  │ trend.py 共享算法 → emotion_trend 信号                  │ │
│  │ → turn_number, context_available, emotion_intensity     │ │
│  │ → risk_flags (escalating_emotion, repetition_loop)      │ │
│  │ session_histories: Dict[session_id, DialogHistory]      │ │
│  │ FIFO 淘汰 (max_sessions=1000)                           │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  ┌─ Analyzers (模块2, async LLM 代工) ────────────────────┐ │
│  │ IntentDecomposer: compound intent → sub_intents[]      │ │
│  │   (AsyncOpenAI + glm-4-flash + response_format=json)    │ │
│  │ EmotionTrendAnalyzer: emotion_sequence → trend+解释     │ │
│  │   (LLM 覆盖规则版 trend, fallback 到 trend.py)          │ │
│  │ timeout + retry + logging 全覆盖                        │ │
│  └────────────────────────────────────────────────────────┘ │
│                                                              │
│  输出: enriched_prob_dict = prob_dict + enrichment 字段      │
│    (emotion/intent 不变, +emotion_trend/turn_number/         │
│     intent_sub/risk_flags/emotion_intensity/m3_version)      │
│                                                              │
│  异常降级: copy.copy(prob_dict) + 注入 contract fields       │
└──────────────────────────────────────────────────────────────┘
↓ enriched_prob_dict
┌──────────────────────────────────────────────────────────────┐
│ M2 路由层 (DONE ✅)                                          │
│  1. StateMatcher.match() → 低置信度拦截(其它) + 确定性映射   │
│  2. SarcasmRuleEngine.match() → 反讽规则拦截 (MVP)          │
│  3. RuleEngine.bind() → 法则描述 + prompt                   │
│  4. LLMClient.call() → LLM 响应                             │
└──────────────────────────────────────────────────────────────┘
 ↓          ↓          ↓          ↓
感知层      路由层      规则层      执行层
(M1+M3)    (拦截器)    (映射)     (LLM)
```

### 2.4 关键技术决策

**意图头改为4分类 + -100掩码** [✅ 已执行]
- 原因：其它类占27%且语义发散，导致模型摆烂，核心4类F1仅34%
- 收益：强迫模型只拟合核心业务意图，情绪Loss仍正常反向传播

**StateMatcher 增加 other_threshold 拦截** [✅ 已执行]
- 原因：感知层不再输出"其它"概率，必须由路由层接管
- 收益：完美践行"两段式路由"，非确定性概率由确定性规则拦截

**PipelineContext 使用 TypedDict** [✅ 已执行]
- 原因：下游调用点全部使用 result['route'] 字典式访问
- 收益：TypedDict 既保留类型提示，又完全兼容字典语法，零破坏性变更

**反讽分类器 MVP 采用硬编码规则** [✅ 已执行]
- 原因：反讽数据极少，无法训练
- 收益：快速验证链路，预留 SarcasmClassifier 小模型接口

**M3 认知层：非破坏性富化中间件** [✅ 已执行] (v4 新增)
- 原因：单轮感知缺乏上下文，无法检测情感升级/重复投诉等趋势信号
- 收益：M1→M3→M2 管道，M3 异常时 graceful degradation 返回原始 prob_dict
- 设计：认知层是纯增量层，不修改 M1/M2 任何源文件

**trend.py 共享趋势算法** [✅ 已执行] (v4 新增)
- 原因：ContextEnricher(T4) 和 EmotionTrendAnalyzer(T6) 共用趋势检测逻辑
- 收益：算法单一真相源，零横向导入（trend.py 不导入 Wave 2 模块）
- 规则：empty/single→first_turn, 全相同→stable, 中性/正面→负面→escalating,
  负面→正面/中性→decreasing, ≥3次方向切换→oscillating

**ProbDict / SubIntent TypedDict** [✅ 已执行] (v4 新增)
- 原因：prob_dict 形状契约脆弱，裸 Dict 无类型保护
- 收益：类型安全，IDE 自动补全，跨层契约可验证

**异常降级 copy.copy + contract fields** [✅ 已执行] (v4 新增)
- 原因：M3 异常时必须保证 M2 能消费 prob_dict
- 收益：copy.copy(prob_dict) 浅拷贝 + 注入 context_available=False/turn_number=1/
  emotion_trend="first_turn"/m3_version="1.0"；ProbDict 值不可变，浅拷贝安全

### 2.5 Guardrails（重构红线）+ v4 新增

**M1/M2 重构红线（v3.6，已遵守）：**
- ❌ 不碰 BizRelevanceChecker（只重构 SarcasmClassifier）
- ❌ 不修改 BaseMockClassifier 基类
- ❌ 不创建抽象 PipelineStep 基类或插件架构
- ❌ 不修改 configs/training_config.py
- ❌ train.py 只改 DataLoader 和 model() 调用，不动其他
- ❌ 不添加日志/指标/监控埋点（M2 层面）
- ❌ 不给整个代码库补充 type hints，只改模块接口
- ❌ 不添加除 pyyaml 外的新依赖

**M3 认知层红线（v4 新增，已遵守）：**
- ❌ 不实现知识图谱模块（Neo4j/Prolog/NetworkX）
- ❌ 不使用 Redis 或外部存储 — v1 纯内存 dict
- ❌ 不创建新的 context 类型替代 PipelineContext — 只能扩展
- ❌ 不修改 FUSE/src/m1/ 或 FUSE/src/m2/ 任何源文件 — M3 纯增量
- ❌ v1 不实现 ImplicitIntentDetector — P1 延后
- ❌ 不在旧 M3_认知层/code/ 目录写代码 — 所有代码在 FUSE/src/m3/
- ❌ 不硬编码标签映射 — 必须读 configs/label_maps.json
- ❌ LLM 调用不得阻塞 — async + timeout + fallback
- ❌ 不使用 as any / # type: ignore — 完整类型注解
- ❌ trend.py 零横向导入 — 不导入 analyzers/pipeline
- ❌ 不修改 FUSE/src/m4/ — M3 计划不涉及 M4 可视化层
- ❌ M3 不计算 state_id — 联合状态 ID 由 M2 负责

### 2.6 M3 认知层 v3 审查修订（4-LLM 联合审查结果）

基于 GLM5.2 / Gemini / Kimi / GPT 四模型独立审查，P0+P1 全部已落地：

**P0（必须修复）— 全部 ✅：**
1. label 映射来自 label_maps.json，不硬编码
2. m1_output=None 时反向概率查找获取 ID
3. 异常降级 = copy.copy() + 显式注入 contract fields
4. trend.py 共享趋势算法（T3.5）
5. FIFO 淘汰逻辑（max_sessions 超限 LRU）
6. ProbDict TypedDict
7. SubIntent TypedDict
8. LLM client 遵循 AGENTS.md（AsyncOpenAI + load_dotenv）
9. LLM 输出移除 risk_level，仅保留 trend + explanation
10. logging 全链路可观测

**P1（建议优化）— 全部 ✅：**
11. 边界测试用例（全负面序列, 正面→中性=稳定, 正面→负面→中性）
12. RiskFlag = str 类型（预留扩展）
13. docstring 明确实例生命周期 = 单请求
14. M3 职责边界：不计算 state_id
15. T5/T6 依赖优化

---

## 三、里程碑与进度

### 3.1 1个月最终目标

**🏆 项目成果（交付物）**
- merge_data.py：输出含-100掩码、靶向扩容后的JSONL数据集 ✅
- model.py & mtl_best.pth：4核心意图+情感双头BERT模型 ✅
- M3 认知层：CognitivePipeline + ContextEnricher + Analyzers ✅ (v4新增)
- router.py：带低置信度拦截的两段式因果路由器 ✅
- api.py & ui.py：FastAPI后端 + Gradio前端双轨展示 🔜 M4 待实现

**🧠 学习成果（面试降维打击心法）**
- 搞懂 -100 掩码在多任务中"分离特征与Loss"的降维打击作用 ✅
- 搞懂"低置信度路由拦截"比"全靠模型硬分类"的工程优越性 ✅
- 搞懂LLM的In-context Learning本质是状态机触发与法则SOP下发 ✅
- 搞懂异构系统的超时降级、宪法防御兜底与流式响应机制 ✅
- 搞懂靶向数据扩容与伪标注的边界 ✅
- 搞懂"逻辑占位、LLM代工"的架构思维 ✅
- 搞懂多轮认知富化：单轮感知 → 上下文趋势 → 深层意图分解 ✅ (v4新增)
- 搞懂算法单一收敛：共享 trend.py 避免 T4/T6 漂移 ✅ (v4新增)
- 搞懂异常降级契约：copy.copy + contract field injection ✅ (v4新增)

### 3.2 阶段里程碑与当前进度

**[M1] 感知层重构与数据扩容 (6.16 - 6.18) ✅ 已完成**

当前状态：4分类意图头 + 3分类情感头，MTLBertModel 已实现

阶段项目成果：
- merge_data.py 更新：落实规则共识（吐槽->投诉，其它->-100）✅
- LLM靶向同义改写脚本：对建议/表扬扩容 ✅
- MTLBertModel 意图头改为4分类 ✅（num_intents=4, num_emotions=3）
- forward() 拆分为纯推理 + compute_loss() ✅

阶段学习成果：
- 搞懂多任务中掩码分离特征与Loss的工程权衡 ✅
- 掌握感知边界锁定思维：小模型只做高置信传感器 ✅

关键文件：FUSE/src/m1/model.py, FUSE/src/m1/dataset.py

---

**[M2] 路由层与两段式状态机 (6.19 - 6.22) ✅ 已完成**

当前状态：StateMatcher + RuleEngine + Router 管道 + SarcasmRuleEngine 全部实现

阶段项目成果：
- StateMatcher 类：other_threshold 低置信度拦截 ✅
- RoutingConfig：阈值外部化到 routing_config.yaml ✅
- RuleEngine 独立类 + rules.yaml ✅
- SarcasmRuleEngine：反讽硬编码规则（表扬-负面 / 投诉-正面）✅
- PipelineContext(TypedDict) + Router 管道拆分 ✅

阶段学习成果：
- 深刻理解从非确定性概率到确定性业务节点的两段式跳转逻辑 ✅
- 掌握用LLM做零样本业务判别的Prompt工程 ✅
- 应用四条设计律进行代码重构 ✅

关键文件：FUSE/src/m2/state_matcher.py, FUSE/src/m2/rule_engine.py,
         FUSE/src/m2/pipeline_context.py, FUSE/src/m2/mock_classifiers.py

---

**[M3] 认知层：上下文富化 + 深层分析 (6.23 - 6.29) ✅ 已完成** (v4 核心更新)

当前状态：M3 认知层基本实现完成，**149 测试全部通过**

阶段项目成果：
- types.py：ProbDict / SubIntent TypedDict ✅
- config.py：M3Config + label_maps.json 加载 + YAML 配置 ✅
- context.py：DialogTurn + DialogHistory(滑动窗口) + ContextEnricher ✅
- trend.py：共享趋势算法（EmotionTrend 枚举 + detect_emotion_trend 函数）✅ [T3.5]
- intent_decomposer.py：IntentDecomposer（AsyncOpenAI + glm-4-flash）✅
- emotion_trend_analyzer.py：EmotionTrendAnalyzer（LLM + trend.py fallback）✅
- analyzers.py：Re-export 层 ✅
- pipeline.py：CognitivePipeline（M1→M3→M2 编排 + 异常降级）✅
- __init__.py：完整模块导出 ✅
- cognitive_config.yaml：M3 配置文件 ✅
- tests/m3/：**149 测试全部通过** ✅

阶段学习成果：
- 搞懂多轮认知富化：单轮感知 → 上下文趋势 → 深层意图分解 ✅
- 搞懂算法单一收敛：共享 trend.py 避免 T4/T6 漂移 ✅
- 搞懂异常降级契约：copy.copy + contract field injection ✅
- 搞懂 TypedDict 跨层契约：ProbDict 类型安全 ✅
- 掌握 4-LLM 联合审查工作流：GLM5.2/Gemini/Kimi/GPT 独立审查 + P0/P1 合并 ✅

关键文件：FUSE/src/m3/*.py (9个文件), FUSE/tests/m3/*.py (8个测试文件)

**v3 审查修订亮点（4-LLM 联合审查 → 全部落地）：**
- T3.5 trend.py：GPT#2 提出，T4/T6 算法去重 → ✅ 已实现
- label_maps.json 契约：GPT#1 + Metis 提出 → ✅ 已实现
- 异常降级 copy.copy：Gemini#3/GPT#3 提出 → ✅ 已实现
- ProbDict/SubIntent TypedDict：GPT#8/#9 提出 → ✅ 已实现
- logging 可观测：GLM5.2#3 提出 → ✅ 已实现

---

**[M4] 闭环可视化与宪法防御 (6.30 - 待定) 🔜 待开始**

当前状态：FUSE/src/m4/ 仅有空 __init__.py

阶段项目成果（计划）：
- FastAPI POST 接口：接收评论 → 调用 M1→M3→M2 管道 → 返回结构化响应
- Gradio 双轨界面：
  - 用户轨：输入评论 → 实时展示路由链路（感知→认知→路由→法则→响应）
  - 管理轨：情绪大盘暗线（静默法则数据趋势图，M3 enrichment 数据可视化）
- 宪法防御模块：关键词硬拦截 + 超时降级
- M3 enrichment 数据消费：emotion_trend, risk_flags, intent_sub 可视化展示

### 3.3 历史进度记录

**5月26日-6月15日 战果盘点**
- ✅ 5.26-27: 基建、数据获取与分层、格式优化
- ✅ 5.28-29: 理论学习（交叉熵损失、ignore_index=-100）
- ❌ 5.28-29: 关键问题发现 — SMP2017-ECDT与业务目标不匹配
- ❌ 5.30-6.4: 策略否决 — LLM伪标签方案存在不可控风险
- ✅ 5.30-6.4: 硬核突破 — 采用SMP2020-EWECT + 人工标注方案
- ✅ 6.4: 数据就绪 — 完成人工标注，产出高质量双标签源数据
- ❌ 6.5-6.15: 5分类MTL训练遭遇滑铁卢 — 意图F1仅34.3%，其它类黑洞效应显现
- ✅ 6.16: 架构重构决议 — 启动Plan C融合版，意图降维4分类+路由层接管模糊态

**6月16日-6月29日 重构与认知层建设（v4 新增记录）**
- ✅ 6.16-6.18 [M1]: 感知层重构完成 — 4分类意图头 + forward()拆分 + 数据掩码
- ✅ 6.19-6.22 [M2]: 路由层重构完成 — StateMatcher + RuleEngine + Router管道 + SarcasmRuleEngine
- ✅ 6.23-6.28 [M3]: 认知层 v1-v2 实现 — types/config/context/analyzers/pipeline 全模块落地
- ✅ 6.29 [M3 v3]: 4-LLM 联合审查（GLM5.2/Gemini/Kimi/GPT）→ 10个P0 + 5个P1 全部修复
  - 新增 T3.5: trend.py 共享趋势算法
  - 新增 ProbDict/SubIntent TypedDict
  - 异常降级改为 copy.copy + contract fields
  - label_maps.json 契约强化
  - logging 全链路可观测
- ✅ 6.29 [M3 v3]: Metis 间隙分析 → 8个 gaps 全部解决
- ✅ 6.30 [M3]: 149 测试全部通过（8.95s），M3 认知层基本完成

---

## 四、执行策略

### 4.1 时间资产分配原则（必须严格遵守）

每日工作生成时，必须按以下5种类型交替安排，不可连续3天纯写代码：
- 单纯学习 (15%)：读文档/论文/源码，理解公式。禁止写项目代码。
- 学习构建 (40%)：边学边写，核心探索。允许报错，代码很丑。
- 单纯项目 (20%)：肌肉记忆，纯工程堆砌。
- 项目反思 (15%)：盯Bug，看日志，分析问题。
- 计划反思 (10%)：止损转向，评估进度。

### 4.2 已完成的执行策略

**M1/M2 重构 Wave 0-3 + FINAL（v3.6 规划，全部已完成 ✅）：**
- Wave 0（数据层）: Task 0.1-0.3 → 数据掩码 + 扩容 + 4分类重训 ✅
- Wave 1（基础层）: Task 1-4 → forward拆分 + StateMatcher + RuleEngine + DataCollator ✅
- Wave 2（组装层）: Task 5-6 → Router管道 + SarcasmRuleEngine ✅
- Wave 3（适配层）: Task 7 → 下游测试 + train.py 适配 ✅
- Wave FINAL: F1-F4 → 4路并行验证 ✅

**M3 认知层 Wave 1-3 + FINAL（v3 规划，全部已完成 ✅）：**
- Wave 1（基础层）: T1(M3Config) + T2(DialogTurn/History) + T3(Fixtures) ✅
- Wave 2（核心逻辑）: T3.5(trend.py) + T4(ContextEnricher) + T5(IntentDecomposer) + T6(EmotionTrendAnalyzer) ✅
- Wave 3（集成层）: T7(CognitivePipeline) ✅
- Wave FINAL: F1-F4 → 待执行（见 4.6）

### 4.3 M3 认知层任务分解（v4 新增，已完成 ✅）

| 任务 | 文件 | 状态 | v3 变更 |
|------|------|------|---------|
| T1 | types.py + config.py + cognitive_config.yaml | ✅ | 新增 ProbDict/SubIntent TypedDict; label_maps.json 加载 |
| T2 | context.py (DialogTurn + DialogHistory) | ✅ | — |
| T3 | tests/m3/conftest.py | ✅ | — |
| T3.5 | trend.py (共享趋势算法) | ✅ | v3 新增：T4/T6 算法去重 |
| T4 | context.py (ContextEnricher) | ✅ | 调用 trend.py; 空 prob_dict 防御; FIFO 淘汰 |
| T5 | intent_decomposer.py | ✅ | 独立实现（不继承 BaseMockClassifier）; logging |
| T6 | emotion_trend_analyzer.py | ✅ | 移除 LLM risk_level; trend.py fallback; logging |
| T7 | pipeline.py + __init__.py | ✅ | 异常降级 copy.copy; m1_output=None 反向查找; logging |

### 4.4 M3 认知层验收标准（已通过 ✅）

```bash
cd FUSE
python -m pytest tests/m3/ -v --tb=short
# Expected: 149 passed, 0 failed ✅

python -m pytest tests/m3/test_pipeline.py::TestM2Compatibility -v
# Expected: PASSED (M3 输出被 M2 StateMatcher 接受) ✅

python -m pytest tests/m3/test_pipeline.py -k "failure" -v
# Expected: PASSED (异常降级返回原始 prob_dict) ✅

python -m pytest tests/m3/test_pipeline.py -k "passthrough" -v
# Expected: PASSED (首轮空历史透传) ✅

python -m pytest tests/m3/test_pipeline.py -k "trend_override" -v
# Expected: PASSED (LLM 趋势覆盖保留 risk_flags) ✅

python -m pytest tests/m3/test_pipeline.py -k "no_hardcoded_labels" -v
# Expected: PASSED (label 来自 label_maps.json) ✅
```

### 4.5 M4 闭环可视化执行策略（v4 新增，待执行 🔜）

**Wave 1（API 后端，可并行）：**
- Task M4-1: FastAPI 应用骨架 + POST /analyze 接口 → deep
  - 输入：用户评论文本 + session_id
  - 管道：M1.predict() → M3.process() → M2.match() → RuleEngine.bind() → LLM.call()
  - 输出：JSON 结构化响应（route, rule_id, enriched_prob_dict, llm_response）
- Task M4-2: 宪法防御中间件 → quick
  - 关键词硬拦截（敏感词过滤）
  - 超时降级（管道任意环节超时 → 返回安全兜底响应）

**Wave 2（前端可视化，依赖 Wave 1）：**
- Task M4-3: Gradio 用户轨界面 → visual-engineering
  - 输入框：用户评论
  - 实时展示：两段路由链路可视化（感知概率 → 认知趋势 → 路由决策 → 法则匹配）
  - M3 enrichment 数据展示：emotion_trend, intent_sub, risk_flags
- Task M4-4: Gradio 管理轨界面 → visual-engineering
  - 情绪大盘暗线：静默法则数据趋势图
  - 多轮对话历史展示（M3 DialogHistory 可视化）

**Wave FINAL（4 并行验证）：**
- F1: 计划合规审计 → oracle
- F2: 代码质量审查 → unspecified-high
- F3: 真实手动 QA → unspecified-high
- F4: 范围保真检查 → deep

**M4 验收标准（计划）：**
```bash
cd FUSE
python -m pytest tests/ -v --tb=short          # 全量测试通过
uvicorn api:app --reload                        # API 启动无错误
curl -X POST http://localhost:8000/analyze -H "Content-Type: application/json" -d '{"text":"服务太差了","session_id":"test"}'
# Expected: JSON 响应含 route, rule_id, enriched_prob_dict
python ui.py                                    # Gradio 界面启动
```

### 4.6 M3 Final Verification（待执行）

M3 认知层实现已完成，待执行 Final Verification Wave：

- [ ] F1. 计划合规审计 → oracle（并行）
  验证 11 个 Must Have 全部实现，11 个 Must NOT Have 全部缺席

- [ ] F2. 代码质量审查 → unspecified-high（并行）
  运行 pytest + 检查类型注解/空catch/print/AI slop

- [ ] F3. 真实手动 QA → unspecified-high（并行）
  执行所有 QA 场景，测试端到端 M1→M3→M2

- [ ] F4. 范围保真检查 → deep（并行）
  验证 T1-T7 spec vs 实现代码 1:1 对应

### 4.7 每日执行指令

当输入"今天是X月X日"时，生成今日具体工作清单，包含：
- 🎯 今日目标（一句话说明今天要粘合/解耦什么）
- 📥 输入依赖（基于昨天的什么产出）
- 🛠️ 具体动作（要看什么文档/画什么图/写什么类什么函数）
- 📤 交付物（今天必须产出的代码文件或认知笔记）
- ⚠️ 避坑指南（今天最容易踩的坑）

---

## 五、附录：代码实现细节

### 5.1 项目实际文件结构（2026-06-30 快照）

```
FUSE/
├── configs/
│   ├── label_maps.json          # 唯一标签映射源（M1/M2/M3 共用）
│   ├── routing_config.yaml     # M2 路由配置（含 other_threshold）
│   ├── rules.yaml              # M2 法则库（15条法则）
│   └── cognitive_config.yaml    # M3 认知层配置
├── src/
│   ├── m1/                      # M1 感知层 ✅
│   │   ├── model.py            # MTLBertModel (4意图+3情感)
│   │   ├── dataset.py          # 数据加载 + -100掩码
│   │   └── download_datasets.py
│   ├── m2/                      # M2 路由层 ✅
│   │   ├── state_matcher.py    # StateMatcher + RoutingConfig
│   │   ├── rule_engine.py      # RuleEngine (rules.yaml 加载)
│   │   ├── pipeline_context.py # PipelineContext TypedDict
│   │   └── mock_classifiers.py # BaseMockClassifier + SarcasmClassifier
│   ├── m3/                      # M3 认知层 ✅ (v4 核心)
│   │   ├── __init__.py         # 完整导出
│   │   ├── types.py            # ProbDict, SubIntent TypedDict
│   │   ├── config.py           # M3Config + label_maps.json 加载
│   │   ├── context.py          # DialogTurn, DialogHistory, ContextEnricher
│   │   ├── trend.py            # 共享趋势算法 (T3.5)
│   │   ├── intent_decomposer.py    # LLM 意图分解
│   │   ├── emotion_trend_analyzer.py  # LLM 情感趋势
│   │   ├── analyzers.py        # Re-export 层
│   │   └── pipeline.py         # CognitivePipeline 编排
│   └── m4/                      # M4 可视化层 🔜 (仅 __init__.py)
├── tests/
│   └── m3/                      # 149 测试全部通过 ✅
│       ├── conftest.py
│       ├── test_config.py
│       ├── test_context.py
│       ├── test_context_enricher.py
│       ├── test_intent_decomposer.py
│       ├── test_emotion_trend_analyzer.py
│       ├── test_trend.py
│       ├── test_pipeline.py
│       └── test_conftest.py
```

### 5.2 详细执行计划

**M1/M2 重构执行计划：**
- 路径：.sisyphus/plans/design-law-refactor.md
- 状态：✅ 已完成

**M3 认知层执行计划：**
- 路径：.sisyphus/plans/m3-cognitive-layer.md
- 状态：✅ 实现完成（149 tests passing），Final Verification 待执行

**M4 可视化层执行计划：**
- 路径：待创建 .sisyphus/plans/m4-visualization.md
- 状态：🔜 待规划

### 5.3 重构与里程碑对应关系

**M1 感知层重构（✅ 已完成）:**
- Task 0.1 (掩码) + Task 0.2 (扩容) + Task 0.3 (4分类) + Task 1 (forward拆分) + Task 4 (MTLDataCollator)

**M2 路由层重构（✅ 已完成）:**
- Task 2 (StateMatcher拦截) + Task 3 (RuleEngine) + Task 5 (Router管道) + Task 6 (SarcasmRuleEngine)
- Task 7 (下游文件 + train.py)

**M3 认知层建设（✅ 已完成）:**
- T1 (M3Config+TypedDict) + T2 (DialogTurn/History) + T3 (Fixtures) + T3.5 (trend.py)
- T4 (ContextEnricher) + T5 (IntentDecomposer) + T6 (EmotionTrendAnalyzer) + T7 (CognitivePipeline)

**M4 可视化层（🔜 待开始）:**
- M4-1 (FastAPI 后端) + M4-2 (宪法防御中间件)
- M4-3 (Gradio 用户轨) + M4-4 (Gradio 管理轨)

### 5.4 M3 认知层 Output 契约

M3 enriched_prob_dict 格式（M2 必须的原始字段不可修改 + M3 enrichment 字段）：

```python
{
    # === M2 必须的原始字段（不可修改）===
    "emotion": {"负面": 0.75, "中性": 0.15, "正面": 0.10},
    "intent": {"投诉": 0.70, "咨询": 0.15, "建议": 0.10, "表扬": 0.05},

    # === M3 enrichment 字段（M2 忽略，M4 可用）===
    "emotion_trend": "escalating",          # escalating|decreasing|oscillating|stable|first_turn
    "turn_number": 3,                        # 当前轮次
    "context_available": true,               # 是否有历史上下文
    "intent_sub": [                          # 复合意图分解结果
        {"intent": "投诉", "target": "服务质量", "confidence": 0.9},
        {"intent": "退款", "target": "订单", "confidence": 0.8}
    ],
    "risk_flags": ["escalating_emotion"],    # 风险标记 (str, 预留扩展)
    "emotion_intensity": 0.75,               # 情感强度 (0-1)
    "m3_version": "1.0"                      # M3 版本标记
}
```

**M3 异常降级行为：**
1. copy.copy(prob_dict) — 浅拷贝，不修改原始引用
2. 注入 contract fields: context_available=False, turn_number=1,
   emotion_trend="first_turn", m3_version="1.0"
3. 返回降级后的 dict — 保证 M2 能消费

### 5.5 关键设计决策汇总

| 决策 | 来源 | 状态 |
|------|------|------|
| 意图头4分类 + -100掩码 | v3.6 | ✅ 已执行 |
| StateMatcher other_threshold 拦截 | v3.6 | ✅ 已执行 |
| PipelineContext TypedDict | v3.6 | ✅ 已执行 |
| 反讽分类器硬编码规则 | v3.6 | ✅ 已执行 |
| M3 非破坏性富化中间件 | v4 (Metis v1) | ✅ 已执行 |
| trend.py 共享趋势算法 | v4 (GPT#2 v3) | ✅ 已执行 |
| ProbDict/SubIntent TypedDict | v4 (GPT#8/#9 v3) | ✅ 已执行 |
| 异常降级 copy.copy + contract fields | v4 (Gemini#3/GPT#3 v3) | ✅ 已执行 |
| label_maps.json 唯一映射源 | v4 (GPT#1 + Metis v3) | ✅ 已执行 |
| LLM logging 全链路 | v4 (GLM5.2#3 v3) | ✅ 已执行 |
| RiskFlag = str 预留扩展 | v4 (Kimi#2 v3) | ✅ 已执行 |
| M3 不计算 state_id | v4 (Kimi#6 v3) | ✅ 已执行 |

---

文档版本: v4.0630
最后更新: 2026年6月30日
当前阶段: M3（认知层）已完成，M4（可视化层）待开始
测试状态: 149 tests passing (FUSE/tests/m3/)
