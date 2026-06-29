"""
4类掩码训练配置
"""  # 模块文档字符串，描述本文件用途

import torch  # 导入PyTorch深度学习框架
from pathlib import Path  # 导入路径处理工具，用于跨平台路径操作
from dataclasses import dataclass  # 导入数据类装饰器，自动生成__init__等方法


@dataclass  # 使用dataclass装饰器，简化类的定义
class TrainingConfig:
    """训练配置"""  # 数据类的简要描述

    # 模型配置
    model_name: str = "bert-base-chinese"  # 预训练模型名称，使用哈工大中文BERT
    num_emotions: int = 3  # 情感分类的类别数（粗粒度）：正面/中性/负面
    num_intents: int = 4  # 意图分类的类别数：投诉/咨询/建议/表扬（其它用-100掩码）

    # 数据配置
    data_dir: Path = Path(__file__).parent.parent / "data"  # 4类掩码数据目录（相对路径）
    train_file: str = "train.jsonl"  # 训练集文件名
    val_file: str = "val.jsonl"  # 验证集文件名
    test_file: str = "test.jsonl"  # 测试集文件名
    rare_state_ids: set | None = None  # 稀有状态ID集合，训练时跳过这些状态的样本

    # 训练超参数
    num_epochs: int = 20  # 训练轮数（最多，可能被early stopping提前终止）
    batch_size: int = 16  # 每个批次的样本数量
    learning_rate: float = 2e-5  # 学习率，BERT微调的典型值
    warmup_steps: int = 100  # 学习率预热步数，从0逐渐升到设定值
    weight_decay: float = 0.01  # 权重衰减系数（L2正则化），防止过拟合
    max_seq_length: int = 128  # 输入文本的最大token长度，超过则截断

    # 优化器配置
    optimizer: str = "adamw"  # 优化器类型，AdamW是BERT微调的标准选择
    scheduler: str = "linear"  # 学习率调度策略，线性衰减到0

    # Early stopping
    early_stopping_patience: int = 3  # 早停耐心值，连续3轮验证指标无改善则停止
    min_delta: float = 0.001  # 最小改善阈值，变化小于此值视为未改善

    # 设备配置
    device: str = "cuda" if torch.cuda.is_available() else "cpu"  # 自动检测GPU，有则用cuda否则cpu
    gradient_accumulation_steps: int = 1  # 梯度累积步数，模拟更大batch_size
    max_grad_norm: float = 1.0  # 梯度裁剪阈值，防止梯度爆炸

    # 日志和检查点
    output_dir: Path = Path(r"H:\AI chat\FUSE\M1_感知层\models")  # 模型检查点保存目录
    log_dir: Path = Path(__file__).parent.parent / "logs"  # 训练日志保存目录
    tensorboard_dir: Path = Path(__file__).parent.parent / "logs" / "tensorboard"  # TensorBoard日志目录
    logging_steps: int = 10  # 每10步记录一次日志
    save_steps: int = 500  # 每500步保存一次模型检查点
    eval_steps: int = 30  # 每30步进行一次验证评估
    save_total_limit: int = 3  # 最多保留最近3个检查点，节省磁盘空间

    # 随机种子
    seed: int = 42  # 随机种子，确保实验可复现

    # 混合精度训练
    fp16: bool = False  # 半精度浮点训练，Windows下可能不稳定，默认关闭
    bf16: bool = False  # BFloat16混合精度训练，需要硬件支持
    
    # 新增配置字段
    classifier_dropout: float = 0.2  # 分类头（MLP）的dropout率，防止过拟合
    bert_dropout: float = 0.1  # BERT内部dropout率，保持预训练默认值
    emotion_loss_weight: float = 0.5  # 情感分类任务的损失权重
    intent_loss_weight: float = 0.5  # 意图分类任务的损失权重
    label_smoothing: float = 0.1  # 标签平滑系数，软化one-hot标签提升泛化
    
    # 类别平衡配置
    use_class_weight: bool = True  # 是否使用类别加权（基于反频率自动计算权重）
    use_weighted_sampling: bool = True  # 是否使用加权采样（WeightedRandomSampler）

    def __post_init__(self):
        """创建必要的目录"""  # dataclass初始化后自动调用的钩子方法
        self.output_dir.mkdir(parents=True, exist_ok=True)  # 创建输出目录（含父目录），已存在则忽略
        self.log_dir.mkdir(parents=True, exist_ok=True)  # 创建日志目录
        self.tensorboard_dir.mkdir(parents=True, exist_ok=True)  # 创建TensorBoard日志目录

        if self.rare_state_ids is None:  # 如果未指定稀有状态ID
            self.rare_state_ids = set()  # 默认不屏蔽任何状态
