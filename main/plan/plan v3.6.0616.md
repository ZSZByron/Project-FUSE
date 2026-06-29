🚀 项目宪法 v3.6：两段式因果路由驱动的舆情治理架构
📋 目录
设计原则
架构设计
里程碑与进度
执行策略
附录：代码实现细节
一、设计原则
核心哲学
"融合"就是把A的输出变成B的输入，但不再是扁平的拼接，而是"问题态"对"法则库"的精准触发。 感知层不追求全知全能，而是锁定高置信边界；模糊与无关态，交由路由层的确定性规则拦截。用最硬核的工程视角，完成端到端的舆情治理Demo。
核心宪法（三大共识）
绝不盲目生成
禁止LLM直接面对原始评论
必须经过"感知+路由"的因果链路过滤
每一层都有明确的职责边界
两段式路由（强化版）
第一层：消解模糊（低置信度拦截/主体相关性/反讽验证）
第二层：绑定确定性策略（法则编号映射）
状态机从非确定性概率跳转到确定性业务节点
接口占位，LLM代工
架构按工业级最高标准设计（预留专项小模型接口）
MVP阶段用LLM Prompt模拟实现
确保1个月交付，验证架构闭环
项目底线
只做"4核心意图+情感"双头MTL（投诉/咨询/建议/表扬 + 情感）
训练时采用 -100 掩码剔除"其它"类干扰，保全核心4类F1
只走OpenAI兼容格式API
只看联合状态（问题态）走两段式状态机路由
如果因果/解耦逻辑导致模型崩溃，立刻退回v2.5的0.5/0.5静态Loss保命
数据策略（重大调整）
❌ 废弃：SMP2017-ECDT（任务型对话意图，与业务目标不匹配）
❌ 废弃：LLM伪标注方案（不可控的幻觉风险）
✅ 采用：SMP2020-EWECT微博情感数据集 + 人工标注舆情意图
✅ 新增：LLM靶向同义改写（仅针对建议/表扬长尾类扩容，规避伪标风险）
理由：用硬核人工+合规改写保障数据与"舆情治理"业务目标的绝对对齐
业务规则共识（v3.6 红线）
其它 = 和甲方主体无关的意图
投诉 = 必须与甲方产品/主体相关（无关则归为其它）
吐槽 = 针对甲方的吐槽映射为投诉
复合诉求 = 意图优先（如：带情绪的提问 = 咨询-负面）
反讽 = 表扬-负面 或 投诉-正面（MVP阶段硬编码，后期切小模型）
二、架构设计
2.1 四条设计律（代码质量原则）
经过M1/M2代码审查，发现存在架构级隐患。应用四条设计律进行重构：
设计律	含义	应用场景	
律一：模块只对自己的域负责	每个模块只管理单一职责，避免上帝类	Router.route() 拆分为管道编排	
律二：可学习的必须是参数	硬编码的阈值和规则必须外部化为可配置参数	StateMatcher阈值外部化到YAML	
律三：创造条件，而不是施加指令	业务规则应该外部化，通过配置"创造条件"而非硬编码"施加指令"	法则库外部化到rules.yaml	
律四：把复杂性推给训练，把简单性留给推理	推理路径极简，训练复杂度外移	MTL意图头改为4分类，-100掩码剥离模糊类	
2.2 重构目标与收益
重构位置	问题	解决方案	预期收益	
MTLBertModel	5分类意图F1崩溃，过拟合严重	意图头改为4分类；merge_data.py将其它类意图掩码为-100	核心4类F1保70%+，情绪学习不受影响	
MTLBertModel.forward()	混合推理和损失计算，推理时传 None 标签	拆分为纯推理 forward() + 独立 compute_loss()	推理/训练职责分明，面试加分	
StateMatcher	缺乏对低置信度的拦截	增加 other_threshold，4类概率均低于此值则路由为"其它"	架构级接管模糊态，践行两段式路由	
Router.route()	上帝类：7个域揉在一个方法	管道模式拆分 + PipelineContext 数据载体	架构清晰度+50%，可视化天然支持	
法则库	15条法则硬编码在 Router._load_rule_library()	外部化到 rules.yaml + 独立 RuleEngine	业务规则热更新	
SarcasmClassifier	阈值 0.5 硬编码在方法内部	外部化到 routing_config.yaml 的 mock_thresholds 节	与 StateMatcher 统一配置管理	
2.3 重构后的架构分层
┌─────────────────────────────────────────────────────────────┐
│ PipelineContext                                              │
│ (数据载体：text → prob_dict → route → rule_id → prompt)     │
└─────────────────────────────────────────────────────────────┘
↓
┌─────────────────────────────────────────────────────────────┐
│ Router (管道编排)                                             │
│ 1. MTLPredictor.predict() → 4意图概率 + 3情绪概率            │
│ 2. StateMatcher.match() → 低置信度拦截(其它) + 确定性映射    │
│ 3. SarcasmRuleEngine.match() → 反讽规则拦截 (MVP)           │
│ 4. RuleEngine.bind() → 法则描述 + prompt                    │
│ 5. LLMClient.call() → LLM 响应                              │
└─────────────────────────────────────────────────────────────┘
 ↓          ↓          ↓          ↓          ↓
感知层      路由层      规则层      法则层      执行层
(4+1头)    (拦截器)    (反讽)     (映射)     (LLM)
2.4 关键技术决策
意图头改为4分类 + -100掩码
原因：其它类占27%且语义发散，导致模型摆烂，核心4类F1仅34%
收益：强迫模型只拟合核心业务意图，情绪Loss仍正常反向传播
StateMatcher 增加 other_threshold 拦截
原因：感知层不再输出"其它"概率，必须由路由层接管
收益：完美践行"两段式路由"，非确定性概率由确定性规则拦截
PipelineContext 使用 TypedDict 而非 dataclass
原因：下游 4 个调用点全部使用 result['route'] 字典式访问
收益：TypedDict 既保留类型提示，又完全兼容字典语法，零破坏性变更
反讽分类器 MVP 采用硬编码规则
原因：反讽数据极少，无法训练；且需覆盖"表扬-负面/投诉-正面"交叉态
收益：快速验证链路，预留 SarcasmClassifier 小模型接口
2.5 Guardrails（重构红线）
❌ 不碰 BizRelevanceChecker（只重构 SarcasmClassifier）
❌ 不修改 BaseMockClassifier 基类
❌ 不创建抽象 PipelineStep 基类或插件架构
❌ 不修改 configs/training_config.py
❌ train.py 只改 DataLoader 和 model() 调用，不动其他
❌ 不添加日志/指标/监控埋点
❌ 不给整个代码库补充 type hints，只改模块接口
❌ 不添加除 pyyaml 外的新依赖
三、里程碑与进度
3.1 1个月最终目标
🏆 项目成果（交付物）
merge_data.py：输出含-100掩码、靶向扩容后的JSONL数据集
model.py & mtl_best.pth：4核心意图+情感双头BERT模型
router.py：带低置信度拦截的两段式因果路由器
api.py & ui.py：FastAPI后端 + Gradio前端双轨展示
🧠 学习成果（面试降维打击心法）
搞懂 -100 掩码在多任务中"分离特征与Loss"的降维打击作用
搞懂"低置信度路由拦截"比"全靠模型硬分类"的工程优越性
搞懂LLM的In-context Learning本质是状态机触发与法则SOP下发
搞懂异构系统的超时降级、宪法防御兜底与流式响应机制
搞懂靶向数据扩容与伪标注的边界
搞懂"逻辑占位、LLM代工"的架构思维
3.2 阶段里程碑与当前进度
[M1] 感知层重构与数据扩容 (6.16 - 6.18) 🔄 紧急重构中
当前状态：基于v3.5训练结果F1崩溃，需重做M1
阶段项目成果：
merge_data.py更新：落实规则共识（吐槽->投诉，其它->-100）
LLM靶向同义改写脚本：对建议/表扬扩容各300条
MTLModel 意图头改为4分类，重新训练出 mtl_best.pth
阶段学习成果：
搞懂多任务中掩码分离特征与Loss的工程权衡
掌握感知边界锁定思维：小模型只做高置信传感器
🛑 止损红线：6.18晚，若核心4类F1仍低于60%，立刻回退5分类+强加权Loss
[M2] 路由层与两段式状态机 (6.19 - 6.22) 🔜 待开始
阶段项目成果：
StateMatcher类：增加 other_threshold 低置信度拦截逻辑
SarcasmRuleEngine：反讽硬编码规则实现（表扬-负面 / 投诉-正面）
完成 v3.5 规划的 Wave 1~3 代码重构（forward拆分、阈值外部化等）
阶段学习成果：
深刻理解从非确定性概率到确定性业务节点的两段式跳转逻辑
掌握用LLM做零样本业务判别的Prompt工程
应用四条设计律进行代码重构
[M3] 认知层与法则驱动执行 (6.23 - 6.25)
阶段项目成果：
RuleEngine类：5意图(含其它)×3情感=15条法则映射
format_prompt函数：法则SOP步骤注入System Prompt
call_llm函数：API调用与降级逻辑
[M4] 闭环可视化与宪法防御 (6.26 - 6.28)
阶段项目成果：
FastAPI的POST接口
Gradio双轨界面：实时展示两段路由链路
情绪大盘暗线：静默法则数据趋势图
宪法防御模块：关键词硬拦截 + 超时降级
3.3 历史进度记录
5月26日-6月15日 战果盘点
✅ 5.26-27: 基建、数据获取与分层、格式优化
✅ 5.28-29: 理论学习（交叉熵损失、ignore_index=-100）
❌ 5.28-29: 关键问题发现 — SMP2017-ECDT与业务目标不匹配
❌ 5.30-6.4: 策略否决 — LLM伪标签方案存在不可控风险
✅ 5.30-6.4: 硬核突破 — 采用SMP2020-EWECT + 人工标注方案
✅ 6.4: 数据就绪 — 完成人工标注，产出高质量双标签源数据
❌ 6.5-6.15: 5分类MTL训练遭遇滑铁卢 — 意图F1仅34.3%，其它类黑洞效应显现
✅ 6.16: 架构重构决议 — 启动Plan C融合版，意图降维4分类+路由层接管模糊态
四、执行策略
4.1 时间资产分配原则（必须严格遵守）
每日工作生成时，必须按以下5种类型交替安排，不可连续3天纯写代码：
单纯学习 (15%)：读文档/论文/源码，理解公式。禁止写项目代码。
学习构建 (40%)：边学边写，核心探索。允许报错，代码很丑。
单纯项目 (20%)：肌肉记忆，纯工程堆砌。
项目反思 (15%)：盯Bug，看日志，分析问题。
计划反思 (10%)：止损转向，评估进度。
4.2 重构执行策略
Wave 0（数据层，最高优先级，M1核心）
Task 0.1: merge_data.py 修改映射与-100掩码 → deep
Task 0.2: 编写 LLM 同义改写 Prompt 并跑批扩容 → deep
Task 0.3: MTLModel 意图头改造为4分类 + 重新训练 → deep
Wave 1（基础层，可并行）
Task 1: model.forward() 拆分 → deep
Task 2: StateMatcher 增加 other_threshold 外部化 → unspecified-high
Task 3: RuleEngine 独立 + rules.yaml → unspecified-high
Task 4: collate_fn → MTLDataCollator → quick
Wave 2（组装层，依赖 Wave 0, 1）
Task 5: PipelineContext + Router 管道拆分 → deep (依赖: 1,2,3)
Task 6: SarcasmRuleEngine 硬编码实现 → quick (依赖: 2)
Wave 3（适配层，依赖 Wave 1,2）
Task 7: 下游测试文件适配 + train.py 适配 + requirements.txt 更新 → unspecified-high (依赖: 1,4,5)
Wave FINAL（4 并行验证）
F1: 计划合规审计 → oracle
F2: 代码质量审查 → unspecified-high
F3: 真实手动 QA → unspecified-high
F4: 范围保真检查 → deep
4.3 重构验收标准
cd FUSE
python test_model.py       # Expected: all pass (4意图头+1情绪头)
python test_collate.py     # Expected: all pass
python test_components.py  # Expected: all pass (含SarcasmRuleEngine)
python test_router_fix.py  # Expected: all pass (含低置信度拦截)
python test_e2e.py         # Expected: all pass
python -c "import yaml; yaml.safe_load(open('configs/routing_config.yaml'))" # 含other_threshold
python -c "import yaml; yaml.safe_load(open('configs/rules.yaml'))"
python -c "from src.rule_engine import RuleEngine"
4.4 每日执行指令
当输入"今天是X月X日"时，生成今日具体工作清单，包含：
🎯 今日目标（一句话说明今天要粘合/解耦什么）
📥 输入依赖（基于昨天的什么产出）
🛠️ 具体动作（要看什么文档/画什么图/写什么类什么函数）
📤 交付物（今天必须产出的代码文件或认知笔记）
⚠️ 避坑指南（今天最容易踩的坑）
五、附录：代码实现细节
5.1 详细执行计划
完整执行计划（含文件引用、验收标准、依赖关系）已保存至：
.sisyphus/plans/design-law-refactor.md
执行命令：/start-work design-law-refactor
5.2 重构与里程碑对应关系
M1 感知层重构: Task 0.1 (掩码) + Task 0.2 (扩容) + Task 0.3 (4分类) + Task 1 (forward拆分) + Task 4 (MTLDataCollator)
M2 路由层重构: Task 2 (StateMatcher拦截) + Task 3 (RuleEngine) + Task 5 (Router管道) + Task 6 (SarcasmRuleEngine)
M2 测试适配: Task 7 (下游文件 + train.py)
文档版本: v3.6
最后更新: 2026年6月16日
当前阶段: M1（感知层重构与数据扩容）