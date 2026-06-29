# M2 路由层 (Routing Layer)

## 概述

M2 路由层负责接收M1模型的预测概率，并根据业务规则进行路由决策，将用户请求分发到适当的处理模块。基于两段式匹配：概率阈值 → 确定性法则绑定。

## 功能范围

- **输入**: M1模型的概率输出（意图+情感）
- **输出**: 路由决策（目标法则/处理流程）
- **核心逻辑**: 状态匹配 + 规则引擎 + LLM增强

## 目录结构

```
M2_路由层/
├── code/              # 路由层配置和工具
│   ├── llm_client.py          # LLM客户端封装
│   └── routing_config.yaml    # 路由规则配置
├── configs/           # 共享配置（指向项目根configs/）
│   └── label_maps.json        # 标签映射
├── tests/             # 路由层测试
│   ├── test_router_fix.py           # 路由修复测试
│   ├── test_router_fix_mock.py      # Mock版本测试
│   ├── test_config.py                # 配置测试
│   ├── test_components.py            # 组件测试（M1残留）
│   ├── test_collate.py               # 数据整理测试（M1残留）
│   └── test_keyword_tools.py         # 关键词工具测试（M1残留）
└── README.md

核心实现位于: src/m2/
├── __init__.py              # 包初始化
├── state_matcher.py         # 两段式状态匹配器
├── rule_engine.py           # 规则引擎管理
├── mock_classifiers.py      # Mock分类器（测试用）
└── pipeline_context.py      # 路由管道上下文
```

## 核心模块

### StateMatcher (src/m2/state_matcher.py)
两段式状态匹配器，负责：
1. **概率阈值检查**: 置信度、联合置信度、其它类别过滤
2. **冲突检测**: 讽刺冲突、高风险模糊判断
3. **法则绑定**: 根据状态ID查找对应法则

**关键方法**:
- `match_state()`: 完整的两段式匹配流程
- `check_conflicts()`: 检测讽刺冲突和高风险模式
- `bind_rule()`: 状态ID到法则的绑定

### RuleEngine (src/m2/rule_engine.py)
独立规则库管理器，支持：
- **YAML加载**: 从配置文件加载规则库
- **法则绑定**: rule_id → strategy/prompt映射
- **降级处理**: 未匹配时回退到通用法则

**关键方法**:
- `bind_rule()`: 根据rule_id获取法则
- `get_strategy()`: 获取策略描述
- `get_prompt()`: 获取LLM提示模板

### PipelineContext (src/m2/pipeline_context.py)
路由管道上下文，管理：
- **LLM客户端**: DeepSeek/GLM API调用
- **配置加载**: label_maps、routing_config
- **路径管理**: 自动定位FUSE根目录

**关键方法**:
- `load_label_maps()`: 加载标签映射
- `load_routing_config()`: 加载路由配置
- `get_llm_client()`: 获取LLM客户端

### MockClassifiers (src/m2/mock_classifiers.py)
Mock分类器，用于测试环境：
- **MockEmotionClassifier**: 模拟M1情感预测
- **MockIntentClassifier**: 模拟M1意图预测

## 输入/输出说明

### 输入格式
```python
# M1模型输出（概率字典）
{
    "text": "用户输入文本",
    "probs": {
        "emotion": [0.1, 0.2, 0.5, 0.1, 0.05, 0.05],  # 6类情感概率
        "intent": [0.2, 0.3, 0.1, 0.1, 0.1, 0.1, 0.05]  # 13类意图概率
    },
    "pred": {
        "emotion_id": 2,    # 预测情感ID (0-5)
        "intent_id": 1,     # 预测意图ID (0-12)
        "state_id": 7       # 联合状态ID (0-14)
    }
}
```

### 输出格式
```python
# 路由决策
{
    "state_id": 7,
    "rule_id": "表扬-正面",
    "strategy": "确认具体表扬内容，询问是否愿意分享...",
    "prompt": "你是一个专业的客服助手...",
    "confidence": 0.85,
    "conflicts": [],
    "fallback": False
}
```

## 路由配置 (code/routing_config.yaml)

### 阈值配置
- `confidence_threshold`: 0.5 - 单类别置信度阈值
- `combined_threshold`: 0.7 - 联合置信度阈值
- `other_threshold`: 0.3 - 其它类别最大阈值

### 冲突对配置
- `sarcasm`: 讽刺冲突对（如 "表扬-负面"）
- `high_risk_fuzzy`: 高风险模糊对（如 "建议-负面"）

## 测试说明

### 核心测试
- `test_router_fix.py`: 路由修复验证，测试5个反讽案例
- `test_router_fix_mock.py`: Mock版本测试（无需GPU）

### 运行测试
```bash
# 从FUSE根目录执行
cd FUSE
pytest tests/M2_路由层/test_router_fix_mock.py -v
```

### 已知问题
- `test_components.py`, `test_collate.py`, `test_keyword_tools.py` 为M1残留，含M1 import路径（不修复）
- `test_config.py` 中 `num_intents=13` 为过期配置（非运行时依赖）

## 依赖关系

### 共享配置
- `configs/label_maps.json`: 意图/情感标签映射
  - 13类细粒度意图 → 4类粗粒度映射
  - 6类情感 → 3类粗粒度映射
  - 15状态联合矩阵（5×3组合）

### LLM API
- DeepSeek Chat API（默认）
- GLM-4 Flash API（备选）

### M1感知层
- 输入: M1模型概率输出
- 依赖: `src.m1` 模块（预测结果格式）

## 开发状态

✅ **已完成**: 核心路由逻辑实现
- ✅ 两段式状态匹配器 (`state_matcher.py`)
- ✅ 规则引擎管理 (`rule_engine.py`)
- ✅ LLM客户端封装 (`llm_client.py`)
- ✅ Mock分类器 (`mock_classifiers.py`)
- ✅ 管道上下文 (`pipeline_context.py`)
- ✅ 测试套件（含反讽测试）
- ✅ YAML配置外部化

⚠️ **待优化**:
- 训练时反讽触发率0%（数据分布问题，非代码问题）
- 部分测试文件import路径过期

## 参考文档

- **M1感知层**: `../M1_感知层/README.md` - 输入数据说明
- **配置说明**: `../../docs/FUSE_module_reference.md` - 模块配置参考
- **标签映射**: `../../configs/label_maps.json` - 类别定义

## 关键设计决策

1. **两段式匹配**: 先概率阈值过滤 → 再确定性法则绑定，避免LLM幻觉
2. **冲突检测**: 讽刺冲突优先级最高，高风险模糊次之
3. **降级处理**: 未匹配法则时回退到通用法则，确保响应可用性
4. **配置外部化**: 规则库通过YAML管理，支持热更新