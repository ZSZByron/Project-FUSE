# FUSE 训练指南

## 📁 目录结构

```
FUSE/
├── checkpoints/              # 模型检查点存储
│   ├── best_model/           # 最佳模型
│   ├── final_model/          # 最终模型
│   └── checkpoint-epoch-N/   # 各epoch检查点
├── logs/                     # 训练日志
│   ├── training_*.log        # 文本日志
│   └── tensorboard/          # TensorBoard日志
└── data/
    ├── processed/            # 处理后的数据
    │   ├── train.jsonl       # 训练集 (950条)
    │   ├── val.jsonl         # 验证集 (113条)
    │   └── test.jsonl        # 测试集 (129条)
    └── raw/                  # 原始数据
```

## 🚀 开始训练

### 1. 检查数据准备

```bash
cd "H:\AI chat\FUSE"
python -c "from src.dataset import MTLDataset; ds = MTLDataset('data/processed/train.jsonl'); print(f'训练样本: {len(ds)}')"
```

### 2. 开始训练

```bash
python train.py
```

### 3. 监控训练

**查看实时日志**:
```bash
Get-Content logs\training_*.log -Tail 20 -Wait
```

**启动TensorBoard**:
```bash
tensorboard --logdir=logs\tensorboard
# 浏览器访问: http://localhost:6006
```

## 📊 训练配置

当前配置 (可在 `configs/training_config.py` 中修改):

```python
# 模型: BERT-base-chinese
# 优化器: AdamW
# 学习率: 2e-5
# 批次大小: 16
# 训练轮数: 20 epochs (带early stopping)
# Early stopping patience: 5
# 梯度累积: 1步
# 最大序列长度: 128
```

## 📈 监控指标

训练过程中会记录以下指标:

- **损失**: 总损失 = 情感损失 + 意图损失
- **情感准确率**: 6类情感分类准确率
- **意图准确率**: 13类意图分类准确率

## 🔄 恢复训练

如果训练中断，可以从检查点恢复:

```python
# 在 train.py 中添加恢复逻辑
# trainer.load_checkpoint("checkpoints/checkpoint-epoch-5")
```

## ⚠️ 常见问题

### 网络连接问题
如果无法下载BERT模型:

1. **手动下载模型**:
   - 从 https://huggingface.co/bert-base-chinese 下载
   - 放到本地目录
   - 修改 `config.model_name` 为本地路径

2. **使用镜像**:
   ```python
   import os
   os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
   ```

### 显存不足
如果RTX 2060显存不足:

1. 减小批次大小: `batch_size=8`
2. 减小最大序列长度: `max_seq_length=64`

### 查看日志位置

- **文本日志**: `logs/training_<进程ID>.log`
- **TensorBoard**: `logs/tensorboard/`
- **检查点**: `checkpoints/`

## 🎯 预期结果

训练完成后，最佳模型会保存在 `checkpoints/best_model/`:

- `pytorch_model.bin` - 模型权重
- `config.json` - 模型配置
- `tokenizer_config.json` - Tokenizer配置
- `vocab.txt` - 词汇表
- `trainer_state.pt` - 训练状态

## 📝 下一步

训练完成后可以:
1. 在测试集上评估模型性能
2. 分析混淆矩阵和错误案例
3. 部署模型进行推理
4. 继续微调特定任务