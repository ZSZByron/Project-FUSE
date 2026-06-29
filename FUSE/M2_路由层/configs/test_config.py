"""
FUSE测试配置 - 用于test_数据集验证
"""

import torch
from pathlib import Path
from dataclasses import dataclass

@dataclass
class TestTrainingConfig:
    """测试训练配置 - 使用小数据集快速验证"""

    # 模型配置
    model_name: str = "bert-base-chinese"
    num_emotions: int = 6
    num_intents: int = 13

    # 数据配置 - 使用test_数据
    data_dir: Path = Path(r"H:\AI chat\FUSE\data\processed")
    train_file: str = "test_100.jsonl"  # 测试用小数据集（JSONL格式）
    val_file: str = "test_100.jsonl"     # 同一数据集用于验证
    test_file: str = "test_100.jsonl"    # 同一数据集用于测试
    rare_state_ids: set = None

    # 训练超参数 - 快速测试设置
    num_epochs: int = 2  # 只训练2轮快速验证
    batch_size: int = 8  # 小批次确保数据充足
    learning_rate: float = 2e-5
    warmup_steps: int = 10  # 减少预热步数
    gradient_accumulation_steps: int = 1  # 梯度累积步数
    max_seq_length: int = 128  # 序列最大长度
    
    # 优化器配置
    weight_decay: float = 0.01  # 权重衰减
    max_grad_norm: float = 1.0  # 梯度裁剪阈值
    
    # 损失权重
    emotion_loss_weight: float = 0.5
    intent_loss_weight: float = 0.5
    label_smoothing: float = 0.1
    
    # 模型架构
    classifier_dropout: float = 0.2  # 分类器dropout率
    bert_dropout: float = 0.1        # BERT内部dropout率
    
    # 输出配置
    output_dir: Path = Path(r"H:\AI chat\FUSE\checkpoints\test_run")
    log_dir: Path = Path(r"H:\AI chat\FUSE\logs\test_run")
    tensorboard_dir: Path = Path(r"H:\AI chat\FUSE\logs\test_run\tensorboard")
    
    # 检查点保存
    save_steps: int = 999999  # 设置为很大的数，实际不会触发（因为只有很少步数）
    eval_steps: int = 10      # 每10步验证一次
    logging_steps: int = 5     # 每5步记录一次日志
    
    # 早停配置
    early_stopping_patience: int = 2  # 容忍2次无改善就停止
    early_stopping_min_delta: float = 0.001   # 最小改善幅度
    patience: int = 2          # 容忍2次无改善就停止
    min_delta: float = 0.001   # 最小改善幅度
    
    # 设备配置
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42  # 随机种子，确保可重复性

    def __post_init__(self):
        """初始化后处理"""
        if self.rare_state_ids is None:
            self.rare_state_ids = set()
            
        # 确保输出目录存在
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)