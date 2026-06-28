"""
FUSE训练配置 - balanced_v6.2 (优化版)
⚠️ 情绪不平衡版本: 正面498/中性1119/负面1483 (1:2.2:3)
数据来源: balanced_v5.jsonl, 大类标签(5意图+3情绪)
优化记录:
  - epochs: 20 → 50 (意图分类需要更多轮次收敛)
  - early_stopping_patience: 3 → 10 (避免过早停止)
  - eval_steps: 30 → 60 (减少评估频率噪声)
  - warmup_ratio: 新增 0.1 (稳定初期训练)
  - emotion_loss_weight: 0.5 → 0.3 (情绪已达标，降权)
  - intent_loss_weight: 0.5 → 0.7 (意图是短板，提权)
"""

import torch
from pathlib import Path
from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """训练配置 - balanced_v5 大类标签训练"""

    # 模型配置
    model_name: str = "bert-base-chinese"
    num_emotions: int = 3  # 大类情绪: 正面/中性/负面
    num_intents: int = 5   # 大类意图: 观点/建议/资讯/表达/投诉

    # 数据配置
    data_dir: Path = Path(__file__).parent / "data"
    train_file: str = "train.jsonl"
    val_file: str = "val.jsonl"
    test_file: str = "test.jsonl"
    rare_state_ids: set | None = None  # 稀有状态ID集合

    # 训练超参数
    num_epochs: int = 50
    batch_size: int = 16
    learning_rate: float = 2e-5
    warmup_ratio: float = 0.1  # 按 total_steps * ratio 计算 warmup_steps
    warmup_steps: int = 100     # 保留旧字段向后兼容，实际被 warmup_ratio 覆盖
    weight_decay: float = 0.01
    max_seq_length: int = 128

    # 优化器配置
    optimizer: str = "adamw"
    scheduler: str = "linear"

    # Early stopping
    early_stopping_patience: int = 10
    min_delta: float = 0.001

    # 设备配置
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0

    # 日志和检查点
    output_dir: Path = Path(__file__).parent / "checkpoints"
    log_dir: Path = Path(__file__).parent / "logs"
    tensorboard_dir: Path = Path(__file__).parent / "logs" / "tensorboard"
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 60
    save_total_limit: int = 3

    # 随机种子
    seed: int = 42

    # 混合精度训练
    fp16: bool = False
    bf16: bool = False

    # 新增配置字段
    classifier_dropout: float = 0.2
    bert_dropout: float = 0.1
    emotion_loss_weight: float = 0.3
    intent_loss_weight: float = 0.7
    label_smoothing: float = 0.1

    # 类别平衡配置
    use_class_weight: bool = True
    use_weighted_sampling: bool = True

    def __post_init__(self):
        """创建必要的目录"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)

        if self.rare_state_ids is None:
            self.rare_state_ids = set()  # ⚠️ 情绪不平衡版本: 不屏蔽任何状态
