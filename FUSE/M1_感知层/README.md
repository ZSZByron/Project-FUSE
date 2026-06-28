# M1 感知层 (Perception Layer)

## 概述

M1 感知层负责原始数据处理和标注融合，为后续的模型训练提供高质量的训练数据。该层完成数据收集、标注、平衡和掩码处理等关键步骤。

## 数据血缘图

```
┌─────────────────┐
│  00_raw 原始数据  │
│                 │
│ • SMP2017        │
│ • SMP2020        │
│ • Auto-labeled   │
└────────┬─────────┘
         │
         ▼
┌─────────────────┐
│ 01_labeled 标注 │
│                 │
│ • DeepSeek标注  │
│ • 智谱GLM标注   │
│ • 人工校验      │
└────────┬─────────┘
         │
         ▼
┌─────────────────┐
│02_balanced_v5   │
│                 │
│ • 数据增强      │
│ • 类别平衡      │
└────────┬─────────┘
         │
         ▼
┌─────────────────┐
│03_balanced_v6   │
│                 │
│ • 深度增强      │
│ • 多轮标注      │
└────────┬─────────┘
         │
         ▼
┌─────────────────┐
│04_balanced_v6.1 │
│                 │
│ • 审计与清理    │
│ • 质量验证      │
└────────┬─────────┘
         │
         ▼
┌─────────────────┐
│05_balanced_v6.2 │
│                 │
│ • 最终增强数据  │
│ • 高置信度样本  │
└────────┬─────────┘
         │
         ▼
┌─────────────────┐
│  06_4类掩码      │
│                 │
│ • 排除"其它"类  │
│ • 官方baseline  │
└─────────────────┘
```

## 目录结构

```
M1_感知层/
├── data/
│   ├── 00_raw/           # 原始数据（SMP2017、SMP2020、auto-labeled）
│   ├── 01_labeled/       # 标注数据（DeepSeek、GLM、人工校验）
│   ├── 02_balanced_v5/   # 数据增强 + 类别平衡
│   ├── 03_balanced_v6/   # 深度增强 + 多轮标注
│   ├── 04_balanced_v6.1_audit/  # 审计与清理
│   ├── 05_balanced_v6.2/ # 最终增强数据（高置信度）
│   └── 06_4类掩码/       # 官方baseline（4类意图，不含"其它"）
└── README.md             # 本文件
```

## 4类掩码官方Baseline说明

**数据路径**: `data/06_4类掩码/`

这是M1感知层的最终输出版本，包含以下关键特性：

### 数据来源
- **上游数据**: `balanced_v6.2`
- **处理方式**: 排除"其它"类别（label_id=-100）
- **最终类别**: 4类意图（投诉、咨询、建议、表扬）

### 模型对比

| 指标 | 13类细粒度模型 | 4类掩码模型 |
|------|---------------|-------------|
| 意图类别 | 13类（含其它） | 4类（不含其它） |
| 训练样本 | 2018 | 1994（排除24个"其它"样本） |
| 模型输出 | intent_id ∈ [0,12] | intent_id ∈ [0,3] |
| 状态标记 | 部分样本intent=-100 | 无掩码，全部有效 |
| 部署建议 | 研究阶段 | **生产推荐** |

### 模型文件
- `data/{train,val,test}.jsonl` - 训练/验证/测试数据
- `preprocess_4class.py` - 4类预处理脚本
- `train.py` - 训练入口
- `evaluate_test.py` - 测试集评估
- `src/` - 模型代码（已提取到项目 `src/m1/`）
- `checkpoints/` - 模型检查点（已提取到项目 `checkpoints/`）

## 关键模块

### 数据处理
- `src/download_datasets.py` - 数据集下载
- `src/preprocessing.py` - 数据预处理
- `src/augmentation.py` - 数据增强

### 标注与融合
- `scripts/label_intent.py` - DeepSeek意图标注
- `scripts/llm_augment.py` - GLM数据增强
- `scripts/llm_supplement.py` - 样本补充

### 训练与评估
- `train.py` - 模型训练（支持4类掩码）
- `evaluate_test.py` - 测试集评估
- `configs/training_config.py` - 训练配置

## 参考文档

- **训练指南**: `../docs/TRAINING_GUIDE.md`
- **测试报告**: `../docs/TRAINING_TEST_REPORT.md`
- **类别权重**: `../docs/CLASS_WEIGHT_AND_GPU_OPTIMIZATION_GUIDE.md`
