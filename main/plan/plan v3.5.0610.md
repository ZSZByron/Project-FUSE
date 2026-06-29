# 🚀 项目宪法 v3.5：两段式因果路由驱动的舆情治理架构

---

## 📋 目录
1. [设计原则](#一设计原则)
2. [架构设计](#二架构设计)
3. [里程碑与进度](#三里程碑与进度)
4. [执行策略](#四执行策略)
5. [附录：代码实现细节](#五附录代码实现细节)

---

## 一、设计原则

### 核心哲学
**"融合"就是把A的输出变成B的输入，但不再是扁平的拼接，而是"问题态"对"法则库"的精准触发。**

我们不信架构哲学的空谈，只信代码粘合与状态流转。用最硬核的工程视角，完成端到端的舆情治理Demo。

### 核心宪法（三大共识）

1. **绝不盲目生成**
   - 禁止LLM直接面对原始评论
   - 必须经过"感知+路由"的因果链路过滤
   - 每一层都有明确的职责边界

2. **两段式路由**
   - 第一层：消解模糊（主体相关性/反讽验证）
   - 第二层：绑定确定性策略（法则编号映射）
   - 状态机从非确定性概率跳转到确定性业务节点

3. **接口占位，LLM代工**
   - 架构按工业级最高标准设计（预留专项小模型接口）
   - MVP阶段用LLM Prompt模拟实现
   - 确保1个月交付，验证架构闭环

### 项目底线
- 只做"意图+情感"双头MTL
- 只走OpenAI兼容格式API
- 只看联合状态（问题态）走两段式状态机路由
- 如果因果/解耦逻辑导致模型崩溃，立刻退回v2.5的0.5/0.5静态Loss保命

### 数据策略（重大调整）
- ❌ 废弃：SMP2017-ECDT（任务型对话意图，与业务目标不匹配）
- ❌ 废弃：LLM伪标注方案（不可控的幻觉风险）
- ✅ 采用：**SMP2020-EWECT微博情感数据集 + 人工标注舆情意图**
- 理由：用硬核人工保障数据与"舆情治理"业务目标的绝对对齐

---

## 二、架构设计

### 2.1 四条设计律（代码质量原则）

经过M1/M2代码审查，发现存在架构级隐患。应用四条设计律进行重构：

| 设计律 | 含义 | 应用场景 |
|--------|------|---------|
| **律一：模块只对自己的域负责** | 每个模块只管理单一职责，避免上帝类 | Router.route() 拆分为管道编排 |
| **律二：可学习的必须是参数** | 硬编码的阈值和规则必须外部化为可配置参数 | StateMatcher阈值外部化到YAML |
| **律三：创造条件，而不是施加指令** | 业务规则应该外部化，通过配置"创造条件"而非硬编码"施加指令" | 法则库外部化到rules.yaml |
| **律四：把复杂性推给训练，把简单性留给推理** | 推理路径极简，训练复杂度外移 | MTLBertModel.forward() 拆分推理和损失 |

### 2.2 重构目标与收益

| 重构位置 | 问题 | 解决方案 | 预期收益 |
|---------|------|---------|---------|
| **MTLBertModel.forward()** | 混合推理和损失计算，推理时传 None 标签 | 拆分为纯推理 `forward()` + 独立 `compute_loss()` | 推理/训练职责分明，面试加分 |
| **StateMatcher** | 阈值（0.35, 0.7）和冲突对硬编码为类属性 | 外部化到 `routing_config.yaml` | 可配置性，避免魔法数字 |
| **Router.route()** | 上帝类：7个域揉在一个方法 | 管道模式拆分 + PipelineContext 数据载体 | 架构清晰度+50%，可视化天然支持 |
| **法则库** | 15条法则硬编码在 Router._load_rule_library() | 外部化到 `rules.yaml` + 独立 RuleEngine | 业务规则热更新 |
| **collate_fn** | 独立函数，需手动传 tokenizer | 封装为 MTLDataCollator 类 | 代码整洁，易用性提升 |
| **SarcasmClassifier** | 阈值 0.5 硬编码在方法内部 | 外部化到 routing_config.yaml 的 mock_thresholds 节 | 与 StateMatcher 统一配置管理 |

### 2.3 重构后的架构分层

```
┌─────────────────────────────────────────────────────────────┐
│                     PipelineContext                           │
│    (数据载体：text → prob_dict → route → rule_id → prompt)    │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                        Router                                 │
│  (管道编排：只做顺序调度，不包含业务逻辑)                      │
│  1. MTLPredictor.predict() → 概率字典                         │
│  2. StateMatcher.match() → 路由 + rule_id                     │
│  3. RuleEngine.bind() → 法则描述 + prompt                     │
│  4. LLMClient.call() → LLM 响应（非静默时）                  │
└─────────────────────────────────────────────────────────────┘
         ↓           ↓              ↓            ↓
    感知层     路由层         法则层       执行层
  (M1完成)   (M2完成)       (M2完成)     (M3完成)
```

### 2.4 关键技术决策

1. **PipelineContext 使用 TypedDict 而非 dataclass**
   - 原因：下游 4 个调用点全部使用 `result['route']` 字典式访问
   - 收益：TypedDict 既保留类型提示，又完全兼容字典语法，零破坏性变更

2. **SarcasmClassifier 阈值与 StateMatcher 阈值分开放置**
   - StateMatcher 阈值放 `routing_config.yaml` 的 `thresholds` 节
   - SarcasmClassifier 阈值放 `routing_config.yaml` 的 `mock_thresholds` 节
   - 原因：语义不同（路由阈值 vs 分类阈值），应独立配置

3. **法则库使用 YAML 格式**
   - 原因：支持多行文本、注释，适合频繁修改的业务规则
   - 对比：JSON 与现有 label_maps.json 风格一致，但多行文本处理不便

4. **原 collate_fn 函数保留不删除**
   - 标注 `@deprecated`，保持向后兼容
   - MTLDataCollator 作为新推荐方式

### 2.5 Guardrails（重构红线）

- ❌ 不碰 BizRelevanceChecker（只重构 SarcasmClassifier）
- ❌ 不修改 BaseMockClassifier 基类
- ❌ 不创建抽象 PipelineStep 基类或插件架构
- ❌ 不修改 configs/training_config.py
- ❌ train.py 只改 DataLoader 和 model() 调用，不动其他
- ❌ 不添加日志/指标/监控埋点
- ❌ 不给整个代码库补充 type hints，只改模块接口
- ❌ 不添加除 pyyaml 外的新依赖

---

## 三、里程碑与进度

### 3.1 1个月最终目标

#### 🏆 项目成果（交付物）
1. `merge_data.py`：输出统一Schema、含-100掩码、标注了多维状态的JSONL数据集
2. `model.py` & `mtl_best.pth`：双头BERT模型（感知层）— 暗藏杀器：感知边界锁定
3. `router.py`：两段式因果路由器 — 封装全链路逻辑
4. `api.py` & `ui.py`：FastAPI后端 + Gradio前端双轨展示

#### 🧠 学习成果（面试降维打击心法）
1. 搞懂 `ignore_index=-100` 在PyTorch底层的掩码逻辑与张量对齐
2. 搞懂MTL联合训练中"不追求单点极致，追求联合状态分布合理性"的工程权衡
3. 搞懂LLM的In-context Learning本质是**状态机触发与法则SOP下发**
4. 搞懂异构系统的超时降级、宪法防御兜底与流式响应机制
5. 搞懂高质量人工标注与LLM伪标签的工程权衡
6. 搞懂"逻辑占位、LLM代工"的架构思维

### 3.2 阶段里程碑与当前进度

#### [M1] 感知层与数据基座 (5.29 - 6.05) ✅ 已完成
- **阶段项目成果**：
  1. 完成SMP2020-EWECT与人工意图标签的合并对齐（13类意图+3类情感，含-100掩码）
  2. 跑通MTLDataset与双头MTLModel类，完成联合训练
- **阶段学习成果**：
  1. 理解PyTorch数据流拼接与-100底层逻辑
  2. 理解高质量人工标注数据的清洗与双标签对齐策略
  3. 掌握感知边界锁定思维：小模型只是传感器，不是大脑

#### [M2] 路由层与两段式状态机 (6.06 - 6.14) 🔄 进行中
**当前日期：6月10日**

- **当前状态**：
  1. ✅ M1 阶段代码基本理解
  2. ✅ 完成四条设计律代码审查
  3. ✅ 识别6个重构目标
  4. 🔄 进行优化重构，继续学习

- **阶段项目成果**：
  1. `StateMatcher`类：第一层模糊消解拦截 + 第二层确定性映射
  2. `SarcasmClassifier`与`BizRelevanceChecker` Mock类
  3. 第二层确定性映射：提纯后的状态绑定具体法则编号

- **阶段学习成果**：
  1. 深刻理解从非确定性概率到确定性业务节点的两段式跳转逻辑
  2. 掌握用LLM做零样本业务判别的Prompt工程
  3. 应用四条设计律进行代码重构

- **剩余工作**：
  1. 完成6个重构目标（详见第二节）
  2. 运行验收标准确保重构质量
  3. 进入M3阶段（法则库矩阵与LLM SOP执行）

- 🛑 **止损红线**：6.14晚，如果LLM代工的Mock判别器误判率极高或延迟爆炸，立刻删除Mock类，退回纯硬编码规则拦截

#### [M3] 认知层与法则驱动执行 (6.15 - 6.22)
- **阶段项目成果**：
  1. `RuleEngine`类：5意图×3情感=15条法则的映射表
  2. `format_prompt`函数：法则SOP步骤注入System Prompt
  3. `call_llm`函数：API调用与降级逻辑

#### [M4] 闭环可视化与宪法防御 (6.23 - 6.25)
- **阶段项目成果**：
  1. FastAPI的POST接口
  2. Gradio双轨界面：实时展示两段路由链路
  3. 情绪大盘暗线：静默法则数据趋势图
  4. 宪法防御模块：关键词硬拦截 + 超时降级

### 3.3 历史进度记录

#### 5月26日-6月4日 战果盘点
- ✅ 5.26-27: 基建、数据获取与分层、格式优化
- ✅ 5.28-29: 理论学习（交叉熵损失、ignore_index=-100）
- ❌ 5.28-29: 关键问题发现 — SMP2017-ECDT与业务目标不匹配
- ❌ 5.30-6.4: 策略否决 — LLM伪标签方案存在不可控风险
- ✅ 5.30-6.4: 硬核突破 — 采用SMP2020-EWECT + 人工标注方案
- ✅ 6.4: 数据就绪 — 完成人工标注，产出高质量双标签源数据

---

## 四、执行策略

### 4.1 时间资产分配原则（必须严格遵守）

每日工作生成时，必须按以下5种类型交替安排，不可连续3天纯写代码：

1. **单纯学习 (15%)**：读文档/论文/源码，理解公式。**禁止写项目代码。**
2. **学习构建 (40%)**：边学边写，核心探索。允许报错，代码很丑。
3. **单纯项目 (20%)**：肌肉记忆，纯工程堆砌。
4. **项目反思 (15%)**：盯Bug，看日志，分析问题。
5. **计划反思 (10%)**：止损转向，评估进度。

### 4.2 重构执行策略

#### Wave 1（基础层，可并行）
- Task 1: model.forward() 拆分 → `deep`
- Task 2: StateMatcher 阈值外部化 → `unspecified-high`
- Task 3: RuleEngine 独立 + rules.yaml → `unspecified-high`
- Task 4: collate_fn → MTLDataCollator → `quick`

#### Wave 2（组装层，依赖 Wave 1）
- Task 5: PipelineContext + Router 管道拆分 → `deep` (依赖: 1,2,3)
- Task 6: SarcasmClassifier 阈值外部化 → `quick` (依赖: 2)

#### Wave 3（适配层，依赖 Wave 1,2）
- Task 7: 下游测试文件适配 + train.py 适配 + requirements.txt 更新 → `unspecified-high` (依赖: 1,4,5)

#### Wave FINAL（4 并行验证）
- F1: 计划合规审计 → `oracle`
- F2: 代码质量审查 → `unspecified-high`
- F3: 真实手动 QA → `unspecified-high`
- F4: 范围保真检查 → `deep`

### 4.3 重构验收标准

```bash
cd FUSE
python test_model.py           # Expected: all pass
python test_collate.py         # Expected: all pass
python test_components.py      # Expected: all pass
python test_router_fix.py      # Expected: all pass (with checkpoint)
python test_router_fix_mock.py # Expected: all pass (with checkpoint)
python test_e2e.py             # Expected: all pass (with checkpoint)
python -c "import yaml; yaml.safe_load(open('configs/routing_config.yaml'))"
python -c "import yaml; yaml.safe_load(open('configs/rules.yaml'))"
python -c "from src.rule_engine import RuleEngine"
python -c "from src.pipeline_context import PipelineContext"
```

### 4.4 每日执行指令

当输入"今天是X月X日"时，生成今日具体工作清单，包含：
- 🎯 今日目标（一句话说明今天要粘合/解耦什么）
- 📥 输入依赖（基于昨天的什么产出）
- 🛠️ 具体动作（要看什么文档/画什么图/写什么类什么函数）
- 📤 交付物（今天必须产出的代码文件或认知笔记）
- ⚠️ 避坑指南（今天最容易踩的坑）

---

## 五、附录：代码实现细节

### 5.1 详细执行计划

完整执行计划（含文件引用、验收标准、依赖关系）已保存至：
`.sisyphus/plans/design-law-refactor.md`

执行命令：`/start-work design-law-refactor`

### 5.2 重构与里程碑对应关系
- **M1 感知层重构**: Task 1 (forward 拆分) + Task 4 (MTLDataCollator)
- **M2 路由层重构**: Task 2 (StateMatcher) + Task 3 (RuleEngine) + Task 5 (Router 管道) + Task 6 (SarcasmClassifier)
- **M2 测试适配**: Task 7 (下游文件 + train.py)

---

**文档版本**: v3.5
**最后更新**: 2026年6月10日
**当前阶段**: M2（路由层重构进行中）
