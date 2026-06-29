这是一份为你定制的项目级管理计划文件。我采用了**里程碑+ 任务拆解+ 验收标准（DoD）**的结构。
你可以将以下内容保存为 `PLAN.md` 放在你的项目根目录下，配合 Git 版本控制以及你看板工具（如 GitHub Projects / Notion / Jira）进行精细化管理。
---
# 📋 项目计划：情感分析与意图识别双轨融合系统
**项目周期**：5月25日 - 6月25日 (1个月)
**核心目标**：吃透多任务学习(MTL)与大模型(LLM) Prompt的融合架构，完成模块化工程落地。
**卦象指引**：恒（稳扎稳打） -> 兑（交流借力） -> 比（水地交融）
---
## 🏁 里程碑概览
- **[M1] 筑基与数据融合** (5.25 - 5.31) - *对应“恒”卦*
- **[M2] MTL核心架构实现** (6.01 - 6.10) - *对应“兑”卦*
- **[M3] LLM接入与双轨融合** (6.11 - 6.20) - *对应“兑转比”*
- **[M4] 工程化封装与闭环** (6.21 - 6.25) - *对应“比”卦*
---
## 📝 详细任务拆解
### [M1] 筑基与数据融合 (5.25 - 5.31)
**目标**：跑通数据流，消除数据孤岛，实现第一层“比附”。
- [ ] **T1.1 项目初始化**
  - 创建项目仓库，初始化 Git
  - 建立工程化目录结构 (`data/`, `models/`, `routers/`, `prompts/`, `utils/`)
  - 配置 Python 虚拟环境 (`requirements.txt` 或 `pyproject.toml`)
  - *DoD*: 成功在本地跑通 `print("Hello Project")`，推送到远程仓库。
- [ ] **T1.2 数据获取与探索**
  - 寻找开源意图识别数据集 (如 SMP2020)
  - 寻找开源情感分析数据集 (如 ChnSentiCorp)
  - 编写探索性脚本，了解数据分布、长度、标签体系
  - *DoD*: 产出数据探索笔记/脚本，明确两份数据的字段含义。
- [ ] **T1.3 数据清洗与统一格式 (融合核心)**
  - 编写清洗脚本：去重、去空、过滤过长文本
  - **统一Schema设计**：将两份数据合并为 `{"text": str, "intent": str|None, "sentiment": str|None}`
  - *DoD*: 生成合并后的统一 JSON/CSV 文件，缺失标签用 `None` 或特定 Mask 值代替。
- [ ] **T1.4 PyTorch 数据流构建**
  - 实现 `Dataset` 类，处理 Tokenization
  - 实现 `DataLoader`，处理 padding 和 batch
  - *DoD*: 能够成功迭代 DataLoader，输出形状正确的 `input_ids`, `attention_mask`, `intent_labels`, `sentiment_labels`。
---
### [M2] MTL核心架构实现 (6.01 - 6.10)
**目标**：吃透共享底层与任务头的设计，实现小模型端到端训练。
- [ ] **T2.1 MTL 模型骨架搭建**
  - 加载 Hugging Face 预训练模型 (如 `bert-base-chinese`)
  - 实现共享编码器
  - 实现双任务特定解耦头
  - *DoD*: 实例化模型，打印模型结构，确认参数量与预期一致。
- [ ] **T2.2 多任务损失函数与训练脚本**
  - 实现 Intent Loss (CrossEntropy) 和 Sentiment Loss (CrossEntropy)
  - **实现动态/静态损失融合**: `Total_Loss = α * Intent_Loss + β * SentimentLoss`
  - 编写 PyTorch 训练循环 (或使用 Hugging Face Trainer 自定义)
  - *DoD*: 模型能在小批量数据上过拟合（Loss降至极低），证明代码逻辑无误。
- [ ] **T2.3 模型评估与调优**
  - 在验证集上计算 Intent Acc, Sentiment Acc, 以及整体 F1
  - 调整超参数 (学习率, α/β权重)
  - *DoD*: 产出一个具备基础可用性能的 MTL 模型权重文件 (`best_mtl_model.bin`)。
- [ ] **T2.4 MTL 推理封装**
  - 编写 `MTLPredictor` 类，接收单条文本，输出意图与情感
  - *DoD*: 命令行调用 `predict("服务太差退款")` 返回结构化字典。
---
### [M3] LLM接入与双轨融合 (6.11 - 6.20)
**目标**：引入大模型能力，设计系统级融合路由，实现核心“比附”。
- [ ] **T3.1 LLM API 接入与 Prompt 工程**
  - 申请 LLM API (DeepSeek / 智谱 / OpenAI 兼容接口)
  - 编写 Prompt 模板：要求模型输出包含意图和情感的 JSON
  - 实现异步请求逻辑 (使用 `asyncio` + `aiohttp` 或 SDK)
  - *DoD*: 成功调用 API 并正确解析出结构化结果。
- [ ] **T3.2 LLM 容错与解析加固**
  - 处理大模型输出的非标准 JSON (编写正则提取或修复逻辑)
  - 处理 API 超时/限流的 Fallback 逻辑
  - *DoD*: 对于乱码、缺失括号的 LLM 输出，解析器不报错并尽可能提取有效信息。
- [ ] **T3.3 融合路由器设计 (高光点)**
  - 实现 `FusionRouter` 类，至少包含以下一种融合策略：
    - *分流策略*: 短文本/高频意图走 MTL；长文本/低置信度/开域走 LLM
    - *投票策略*: MTL 与 LLM 结果冲突时的仲裁逻辑
  - *DoD*: 路由器可根据输入特征，动态选择推理路径并输出最终统一结果。
---
### [M4] 工程化封装与闭环 (6.21 - 6.25)
**目标**：像水流浸润大地一样，将所有模块无缝串联，交付完整项目。
- [ ] **T4.1 FastAPI 服务封装**
  - 设计 API 接口规范 (请求体/响应体的 Pydantic Model)
  - 将 `FusionRouter` 挂载到 FastAPI 路由中
  - *DoD*: 启动 `uvicorn`，通过 Postman/curl 发送请求可获取正确响应。
- [ ] **T4.2 交互式前端界面**
  - 使用 Gradio 或 Streamlit 快速搭建交互界面
  - 支持输入文本，实时展示 MTL结果、LLM结果、以及最终融合结果
  - *DoD*: 浏览器打开页面，可顺畅体验完整流程。
- [ ] **T4.3 项目文档与收尾**
  - 编写专业的 `README.md` (项目背景、架构图、运行指南、技术栈)
  - 代码重构与去重，添加必要注释
  - *DoD*: 任何人 clone 仓库后，按照 README 一步到位跑起项目。
---
## 🛠️ 项目管理建议 (配合 opencode/Git)
1. **分支策略**：
   - `main` 分支保持稳定可运行。
   - 每完成一个大的 Milestone (如 M1, M2)，合并一次。
   - 日常开发使用 `feat/data-pipeline`, `feat/mtl-model` 等特性分支。
2. **Commit 规范**：
   - 采用约定式提交：`feat: 实现MTL双头架构`, `fix: 修复LLM输出JSON解析错误`, `docs: 更新README架构图`。
3. **看板追踪**：
   - 如果使用 GitHub Projects，将上述 `- [ ]` 任务转化为 Issue，打上 `M1`, `M2` 的 Label，拖拽到 Todo / In Progress / Done 列。
4. **每日反思 (对应“恒”卦)**：
   - 每天结束编码前，更新 `PLAN.md` 中的复选框 `[x]`，并在 Git 提交信息中简述今天遇到的卡点（兑卦的交流需求）和明天的重点。