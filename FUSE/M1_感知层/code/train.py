"""
FUSE多任务学习训练脚本
支持完整的训练循环、验证、检查点保存和TensorBoard日志
"""

import os
from dotenv import load_dotenv
load_dotenv()
import sys

# ⚠️ 必须在导入transformers之前设置镜像
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Optional
import logging
from collections import Counter

# 添加src目录到路径
sys.path.append(str(Path(__file__).parent / "src"))  # 将src目录加入Python模块搜索路径

from src.model import MTLBertModel, create_model  # 导入多任务BERT模型和工厂函数
from src.dataset import MTLDataset, MTLDataCollator  # 导入数据集类和批处理函数
from configs.training_config import TrainingConfig  # 导入训练配置类


def setup_logging(log_dir: Path) -> logging.Logger:  # 配置日志系统
    """设置日志"""  # 同时输出到文件和控制台
    log_dir.mkdir(parents=True, exist_ok=True)  # 确保日志目录存在
    log_file = log_dir / f"training_{os.getpid()}.log"  # 以进程ID命名日志文件，避免多进程冲突

    logging.basicConfig(  # 配置日志格式和输出
        level=logging.INFO,  # 日志级别为INFO
        format='%(asctime)s - %(levelname)s - %(message)s',  # 格式：时间-级别-消息
        handlers=[  # 设置双输出处理器
            logging.FileHandler(log_file, encoding='utf-8'),  # 文件输出（UTF-8编码）
            logging.StreamHandler(sys.stdout)  # 控制台输出
        ]
    )

    return logging.getLogger(__name__)  # 返回当前模块的logger


def set_seed(seed: int):  # 设置全局随机种子
    """设置随机种子"""  # 确保实验可复现
    torch.manual_seed(seed)  # 设置PyTorch CPU随机种子
    torch.cuda.manual_seed_all(seed)  # 设置所有GPU的随机种子
    np.random.seed(seed)  # 设置NumPy随机种子


def compute_metrics(preds: np.ndarray, labels: np.ndarray) -> Dict[str, float]:  # 计算分类评估指标
    """计算准确率和F1（宏平均）"""  # 支持accuracy、precision、recall、F1-macro
    mask = labels != -100  # 创建有效标签掩码（排除-100的掩码标签）
    valid_preds = preds[mask]  # 筛选有效预测值
    valid_labels = labels[mask]  # 筛选有效真实标签

    if len(valid_labels) == 0:  # 如果没有有效标签
        return {"accuracy": 0.0, "f1_macro": 0.0, "precision_macro": 0.0, "recall_macro": 0.0}  # 返回全零指标

    accuracy = (valid_preds == valid_labels).mean()  # 计算准确率
    metrics = {"accuracy": float(accuracy)}  # 初始化指标字典

    try:  # 尝试使用sklearn计算更详细的指标
        from sklearn.metrics import f1_score, precision_score, recall_score  # 延迟导入sklearn
        metrics["f1_macro"] = float(f1_score(valid_labels, valid_preds, average="macro", zero_division=0))  # 宏平均F1
        metrics["precision_macro"] = float(precision_score(valid_labels, valid_preds, average="macro", zero_division=0))  # 宏平均精确率
        metrics["recall_macro"] = float(recall_score(valid_labels, valid_preds, average="macro", zero_division=0))  # 宏平均召回率
    except ImportError:  # sklearn未安装
        pass  # sklearn 未安装时跳过 F1 指标

    return metrics  # 返回指标字典


class EarlyStopping:  # 早停机制类
    """Early stopping机制"""  # 当验证损失连续patience轮无改善时停止训练

    def __init__(self, patience: int = 5, min_delta: float = 0.001):  # 构造函数
        self.patience = patience  # 耐心值：允许连续多少轮不改善
        self.min_delta = min_delta  # 最小改善阈值
        self.counter = 0  # 连续未改善的计数器
        self.best_score = None  # 历史最佳验证损失
        self.early_stop = False  # 是否触发早停的标志

    def __call__(self, val_loss: float) -> bool:  # 调用接口，传入验证损失
        import math  # NaN安全处理
        if math.isnan(val_loss) or math.isinf(val_loss):  # NaN/Inf损失跳过，不触发早停也不更新最佳值
            return False

        if self.best_score is None:  # 第一次调用
            self.best_score = val_loss  # 初始化最佳分数
            return False  # 不触发早停

        if val_loss < self.best_score - self.min_delta:  # 验证损失有显著改善
            self.best_score = val_loss  # 更新最佳分数
            self.counter = 0  # 重置计数器
        else:  # 验证损失未改善
            self.counter += 1  # 计数器+1
            if self.counter >= self.patience:  # 连续未改善次数达到耐心值
                self.early_stop = True  # 触发早停

        return self.early_stop  # 返回是否触发早停


class Trainer:  # FUSE训练器类
    """FUSE训练器"""  # 封装完整的训练、验证、检查点管理流程

    def __init__(self, config: TrainingConfig):  # 构造函数：初始化模型、数据、优化器等
        self.config = config  # 保存配置
        self.logger = setup_logging(config.log_dir)  # 初始化日志系统
        self.set_seed()  # 设置随机种子

        # 创建模型和tokenizer
        self.logger.info(f"Loading model: {config.model_name}")  # 记录模型加载信息
        self.model = create_model(  # 创建多任务BERT模型
            model_name=config.model_name,  # 模型名称
            num_emotions=config.num_emotions,  # 情感类别数
            num_intents=config.num_intents,  # 意图类别数
            device=config.device,  # 目标设备
            classifier_dropout=config.classifier_dropout,  # 分类头dropout
            bert_dropout=config.bert_dropout,  # BERT内部dropout
        )
        self.tokenizer = BertTokenizer.from_pretrained(config.model_name)  # 加载与模型匹配的分词器

        # 创建数据集
        self.logger.info("Loading datasets...")  # 记录数据加载信息
        self.train_dataset = self._load_dataset(config.data_dir / config.train_file)  # 加载训练集
        self.val_dataset = self._load_dataset(config.data_dir / config.val_file)  # 加载验证集

        # 创建数据加载器
        self.collator = MTLDataCollator(self.tokenizer, config.max_seq_length)  # 创建批处理器
        
        # 计算样本权重（用于 WeightedRandomSampler）
        sample_weights = self._compute_sample_weights(config.data_dir / config.train_file)
        
        # 创建训练集 DataLoader
        if sample_weights is not None:
            # 使用 WeightedRandomSampler
            weighted_sampler = WeightedRandomSampler(
                weights=sample_weights.tolist(),  # 转换为 list
                num_samples=len(sample_weights),
                replacement=True
            )
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=config.batch_size,
                sampler=weighted_sampler,  # 使用加权采样替代 shuffle
                collate_fn=self.collator
            )
            self.logger.info("Using WeightedRandomSampler for training data")
        else:
            # 使用标准 shuffle
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=config.batch_size,
                shuffle=True,  # 训练时打乱数据
                collate_fn=self.collator
            )
        self.val_loader = DataLoader(  # 验证集DataLoader
            self.val_dataset,  # 验证数据集
            batch_size=config.batch_size,  # 批大小
            shuffle=False,  # 验证不打乱
            collate_fn=self.collator  # 使用MTLDataCollator批处理
        )

        # 优化器和学习率调度器
        self.optimizer = AdamW(  # 创建AdamW优化器
            self.model.parameters(),  # 模型所有可训练参数
            lr=config.learning_rate,  # 学习率
            weight_decay=config.weight_decay  # 权重衰减
        )

        total_steps = len(self.train_loader) * config.num_epochs // config.gradient_accumulation_steps  # 计算总训练步数
        self.scheduler = get_linear_schedule_with_warmup(  # 创建线性学习率调度器
            self.optimizer,  # 优化器
            num_warmup_steps=config.warmup_steps,  # 预热步数
            num_training_steps=total_steps  # 总训练步数
        )

        # TensorBoard
        self.writer = SummaryWriter(config.tensorboard_dir)  # 创建TensorBoard日志写入器

        # Early stopping
        self.early_stopping = EarlyStopping(  # 创建早停实例
            patience=config.early_stopping_patience,  # 耐心值
            min_delta=config.min_delta  # 最小改善阈值
        )

        # 训练状态
        self.global_step = 0  # 全局训练步数计数器
        self.best_val_loss = float('inf')  # 历史最佳验证损失（初始为无穷大）
        self.start_epoch = 0  # 起始epoch（支持断点续训）

        # 计算类别权重
        self.intent_class_weights = self._compute_class_weights(config.data_dir / config.train_file)

        self.logger.info(f"Training samples: {len(self.train_dataset)}")  # 记录训练集大小
        self.logger.info(f"Validation samples: {len(self.val_dataset)}")  # 记录验证集大小
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")  # 记录模型参数量

    def set_seed(self):  # 设置随机种子
        """设置随机种子"""  # 调用全局set_seed函数
        set_seed(self.config.seed)  # 使用配置中的种子值

    def _load_dataset(self, jsonl_path: Path) -> MTLDataset:  # 加载数据集
        """加载数据集"""  # 创建MTLDataset实例，传入稀有状态ID
        return MTLDataset(  # 返回数据集实例
            jsonl_path=jsonl_path,  # JSONL文件路径
            rare_state_ids=self.config.rare_state_ids  # 稀有状态ID集合
        )

    def _compute_class_weights(self, jsonl_path: Path) -> Optional[torch.Tensor]:
        """
        从训练数据计算类别权重（基于反频率）
        
        Args:
            jsonl_path: 训练数据JSONL文件路径
        
        Returns:
            形状为 (num_intents,) 的权重张量，或 None（如果不需要加权）
        """
        if not self.config.use_class_weight:
            return None
        
        # 统计 intent_label 分布（排除 -100 掩码）
        intent_counts = Counter()
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    intent_id = data.get('intent_id', -100)
                    if intent_id != -100:  # 排除掩码
                        intent_counts[intent_id] += 1
        
        # 如果没有有效样本，返回 None
        if not intent_counts:
            self.logger.warning("No valid intent labels found for class weight computation")
            return None
        
        # 计算反频率权重: weight[i] = total / (num_classes * count[i])
        total = sum(intent_counts.values())
        num_classes = self.config.num_intents
        
        weights = torch.zeros(num_classes, dtype=torch.float32)
        for i in range(num_classes):
            count = intent_counts.get(i, 0)
            if count > 0:
                weights[i] = total / (num_classes * count)
            else:
                weights[i] = 1.0  # 无样本类别权重设为1
        
        # 记录权重信息
        self.logger.info(f"Class weights computed: {weights.tolist()}")
        self.logger.info(f"Intent distribution: {dict(intent_counts)}")
        
        # 移到目标设备
        return weights.to(self.config.device)

    def _compute_sample_weights(self, jsonl_path: Path) -> Optional[torch.Tensor]:
        """
        计算每个样本的权重（用于 WeightedRandomSampler）
        
        Args:
            jsonl_path: 训练数据JSONL文件路径
        
        Returns:
            形状为 (num_samples,) 的权重张量，或 None（如果不需要加权采样）
        """
        if not self.config.use_weighted_sampling:
            return None
        
        # 统计 intent_label 分布（排除 -100 掩码）
        intent_counts = Counter()
        samples = []
        
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    intent_id = data.get('intent_id', -100)
                    samples.append(intent_id)
                    if intent_id != -100:  # 排除掩码
                        intent_counts[intent_id] += 1
        
        # 如果没有有效样本，返回 None
        if not intent_counts:
            self.logger.warning("No valid intent labels found for sample weight computation")
            return None
        
        # 计算每个类别的权重
        total = sum(intent_counts.values())
        num_classes = self.config.num_intents
        
        class_weights = {}
        for i in range(num_classes):
            count = intent_counts.get(i, 0)
            if count > 0:
                class_weights[i] = total / (num_classes * count)
            else:
                class_weights[i] = 1.0
        
        # 为每个样本分配权重
        sample_weights = []
        for intent_id in samples:
            if intent_id != -100:
                sample_weights.append(class_weights.get(intent_id, 1.0))
            else:
                sample_weights.append(1.0)  # 掩码样本权重为1
        
        return torch.tensor(sample_weights, dtype=torch.float32)

    def _compute_loss(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        计算多任务损失
        
        Args:
            outputs: 模型输出字典，包含 emotion_logits 和 intent_logits
            batch: 批数据字典，包含 emotion_label 和 intent_label
        
        Returns:
            总损失 (emotion_loss * weight + intent_loss * weight)
        """
        # 损失函数
        emotion_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=self.config.label_smoothing)
        
        # Intent loss 使用类别权重（如果启用）
        if self.intent_class_weights is not None:
            intent_loss_fct = torch.nn.CrossEntropyLoss(
                weight=self.intent_class_weights,
                ignore_index=-100,
                label_smoothing=self.config.label_smoothing
            )
        else:
            intent_loss_fct = torch.nn.CrossEntropyLoss(
                ignore_index=-100,
                label_smoothing=self.config.label_smoothing
            )
        
        # 计算情感损失（处理全掩码批次：所有标签为-100时返回零损失）
        emo_labels = batch['emotion_label'].view(-1)
        int_labels = batch['intent_label'].view(-1)
        emo_valid = (emo_labels != -100).any()
        int_valid = (int_labels != -100).any()

        emotion_loss = emotion_loss_fct(
            outputs['emotion_logits'].view(-1, self.config.num_emotions),
            emo_labels
        ) if emo_valid else torch.tensor(0.0, device=emo_labels.device)

        intent_loss = intent_loss_fct(
            outputs['intent_logits'].view(-1, self.config.num_intents),
            int_labels
        ) if int_valid else torch.tensor(0.0, device=int_labels.device)
        
        # 加权总损失
        total_loss = emotion_loss * self.config.emotion_loss_weight + intent_loss * self.config.intent_loss_weight
        
        return total_loss

    def train_epoch(self, epoch: int) -> Dict[str, float]:  # 训练一个epoch
        """训练一个epoch"""  # 遍历所有训练数据，更新模型参数
        self.model.train()  # 设置模型为训练模式（启用dropout等）
        total_loss = 0  # 累计总损失
        total_emotion_correct = 0  # 累计情感分类正确数
        total_intent_correct = 0  # 累计意图分类正确数
        total_emotion_samples = 0  # 累计有效情感样本数
        total_intent_samples = 0  # 累计有效意图样本数

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}")  # 创建进度条

        for step, batch in enumerate(progress_bar):  # 遍历每个batch
            # 移动到设备
            batch = {k: v.to(self.config.device) for k, v in batch.items()}  # 将batch中所有tensor移到GPU/CPU

            # 前向传播
            outputs = self.model(  # 执行模型前向传播
                input_ids=batch['input_ids'],  # 输入token ID
                attention_mask=batch['attention_mask'],  # 注意力掩码
            )

            loss = self._compute_loss(outputs, batch)  # 计算损失
            total_loss += loss.item()  # 累加损失值

            # 反向传播
            if self.config.gradient_accumulation_steps > 1:  # 如果启用梯度累积
                loss = loss / self.config.gradient_accumulation_steps  # 损失除以累积步数，确保等效batch_size

            loss.backward()  # 反向传播计算梯度
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)  # 梯度裁剪，防止梯度爆炸

            # 更新参数
            if (step + 1) % self.config.gradient_accumulation_steps == 0:  # 达到累积步数时更新参数
                self.optimizer.step()  # 优化器更新权重
                self.scheduler.step()  # 学习率调度器更新学习率
                self.optimizer.zero_grad()  # 清零梯度
                self.global_step += 1  # 全局步数+1

            # 计算准确率
            with torch.no_grad():  # 不计算梯度（节省内存）
                emotion_preds = torch.argmax(outputs['emotion_logits'], dim=-1)  # 情感预测：取最大logits的索引
                intent_preds = torch.argmax(outputs['intent_logits'], dim=-1)  # 意图预测：取最大logits的索引

                emotion_mask = batch['emotion_label'] != -100  # 有效情感标签掩码
                intent_mask = batch['intent_label'] != -100  # 有效意图标签掩码

                if emotion_mask.any():  # 如果存在有效情感标签
                    total_emotion_correct += (emotion_preds[emotion_mask] == batch['emotion_label'][emotion_mask]).sum().item()  # 统计情感预测正确数
                    total_emotion_samples += emotion_mask.sum().item()  # 累加有效情感样本数

                if intent_mask.any():  # 如果存在有效意图标签
                    total_intent_correct += (intent_preds[intent_mask] == batch['intent_label'][intent_mask]).sum().item()  # 统计意图预测正确数
                    total_intent_samples += intent_mask.sum().item()  # 累加有效意图样本数

            # 记录日志
            if self.global_step % self.config.logging_steps == 0:  # 达到日志记录间隔
                avg_loss = total_loss / (step + 1)  # 计算平均损失
                emotion_acc = total_emotion_correct / max(total_emotion_samples, 1)  # 情感准确率
                intent_acc = total_intent_correct / max(total_intent_samples, 1)  # 意图准确率

                self.writer.add_scalar('Train/Loss', avg_loss, self.global_step)  # TensorBoard记录训练损失
                self.writer.add_scalar('Train/Emotion_Acc', emotion_acc, self.global_step)  # 记录情感准确率
                self.writer.add_scalar('Train/Intent_Acc', intent_acc, self.global_step)  # 记录意图准确率

                progress_bar.set_postfix({  # 更新进度条后缀显示
                    'loss': f'{avg_loss:.4f}',  # 当前平均损失
                    'emo_acc': f'{emotion_acc:.3f}',  # 情感准确率
                    'int_acc': f'{intent_acc:.3f}'  # 意图准确率
                })

            # 保存检查点
            if self.global_step % self.config.save_steps == 0:  # 达到检查点保存间隔
                self.save_checkpoint(f"checkpoint-step-{self.global_step}")  # 保存步级检查点

            # 验证
            if self.global_step % self.config.eval_steps == 0:  # 达到验证评估间隔
                val_metrics = self.validate()  # 执行验证评估
                self.logger.info(f"Step {self.global_step} - Val Loss: {val_metrics['loss']:.4f}, "  # 记录验证损失
                               f"Emo Acc: {val_metrics['emotion_acc']:.3f}, "  # 记录情感准确率
                               f"Int Acc: {val_metrics['intent_acc']:.3f}, "  # 记录意图准确率
                               f"Emo F1: {val_metrics.get('emotion_f1', 0.0):.3f}, "  # 记录情感F1
                               f"Int F1: {val_metrics.get('intent_f1', 0.0):.3f}")  # 记录意图F1

                # Early stopping
                if self.early_stopping(val_metrics['loss']):  # 检查是否触发早停
                    self.logger.info("Early stopping triggered!")  # 记录早停触发
                    # 返回当前训练指标而不是None
                    return {
                        'loss': total_loss / len(self.train_loader),
                        'emotion_acc': total_emotion_correct / max(total_emotion_samples, 1),
                        'intent_acc': total_intent_correct / max(total_intent_samples, 1)
                    }  # 提前结束训练

                # 保存最佳模型
                if val_metrics['loss'] < self.best_val_loss:  # 验证损失创新低
                    self.best_val_loss = val_metrics['loss']  # 更新最佳损失
                    self.save_checkpoint("best_model_augmented")  # 保存增强训练最佳模型检查点（不覆盖原始best_model）

        return {  # 返回epoch级别的训练指标
            'loss': total_loss / len(self.train_loader),  # 平均损失
            'emotion_acc': total_emotion_correct / max(total_emotion_samples, 1),  # 情感准确率
            'intent_acc': total_intent_correct / max(total_intent_samples, 1)  # 意图准确率
        }

    @torch.no_grad()  # 装饰器：整个方法内不计算梯度
    def validate(self) -> Dict[str, float]:  # 验证评估
        """验证"""  # 在验证集上评估模型性能
        self.model.eval()  # 设置模型为评估模式（禁用dropout等）
        total_loss = 0  # 累计验证损失
        total_emotion_correct = 0  # 累计情感预测正确数
        total_intent_correct = 0  # 累计意图预测正确数
        total_emotion_samples = 0  # 累计有效情感样本数
        total_intent_samples = 0  # 累计有效意图样本数

        # 收集所有预测和标签（用于F1计算）
        all_emotion_preds = []  # 收集所有情感预测值
        all_emotion_labels = []  # 收集所有情感真实标签
        all_intent_preds = []  # 收集所有意图预测值
        all_intent_labels = []  # 收集所有意图真实标签

        for batch in tqdm(self.val_loader, desc="Validation", leave=False):  # 遍历验证集每个batch
            batch = {k: v.to(self.config.device) for k, v in batch.items()}  # 将数据移到设备

            outputs = self.model(  # 前向传播
                input_ids=batch['input_ids'],  # 输入token ID
                attention_mask=batch['attention_mask'],  # 注意力掩码
            )

            loss = self._compute_loss(outputs, batch)  # 计算损失
            total_loss += loss.item()  # 累加损失

            # 计算准确率
            emotion_preds = torch.argmax(outputs['emotion_logits'], dim=-1)  # 情感预测结果
            intent_preds = torch.argmax(outputs['intent_logits'], dim=-1)  # 意图预测结果

            emotion_mask = batch['emotion_label'] != -100  # 有效情感标签掩码
            intent_mask = batch['intent_label'] != -100  # 有效意图标签掩码

            if emotion_mask.any():  # 存在有效情感标签
                total_emotion_correct += (emotion_preds[emotion_mask] == batch['emotion_label'][emotion_mask]).sum().item()  # 统计正确数
                total_emotion_samples += emotion_mask.sum().item()  # 累加样本数
                all_emotion_preds.append(emotion_preds[emotion_mask].cpu().numpy())  # 收集预测值到CPU
                all_emotion_labels.append(batch['emotion_label'][emotion_mask].cpu().numpy())  # 收集标签到CPU

            if intent_mask.any():  # 存在有效意图标签
                total_intent_correct += (intent_preds[intent_mask] == batch['intent_label'][intent_mask]).sum().item()  # 统计正确数
                total_intent_samples += intent_mask.sum().item()  # 累加样本数
                all_intent_preds.append(intent_preds[intent_mask].cpu().numpy())  # 收集预测值到CPU
                all_intent_labels.append(batch['intent_label'][intent_mask].cpu().numpy())  # 收集标签到CPU

        # 计算F1指标
        emotion_f1_metrics = compute_metrics(  # 计算情感分类的详细指标
            np.concatenate(all_emotion_preds), np.concatenate(all_emotion_labels)  # 拼接所有batch的预测和标签
        ) if all_emotion_preds else {"accuracy": 0.0, "f1_macro": 0.0}  # 无有效标签时返回零值

        intent_f1_metrics = compute_metrics(  # 计算意图分类的详细指标
            np.concatenate(all_intent_preds), np.concatenate(all_intent_labels)  # 拼接所有batch的预测和标签
        ) if all_intent_preds else {"accuracy": 0.0, "f1_macro": 0.0}  # 无有效标签时返回零值

        return {  # 返回验证指标字典
            'loss': total_loss / len(self.val_loader),  # 平均验证损失
            'emotion_acc': total_emotion_correct / max(total_emotion_samples, 1),  # 情感准确率
            'intent_acc': total_intent_correct / max(total_intent_samples, 1),  # 意图准确率
            'emotion_f1': emotion_f1_metrics.get('f1_macro', 0.0),  # 情感F1-macro
            'intent_f1': intent_f1_metrics.get('f1_macro', 0.0),  # 意图F1-macro
        }

    def save_checkpoint(self, checkpoint_name: str):  # 保存模型检查点
        """保存检查点（含 BERT 原始配置，确保加载兼容）"""  # 保存模型、分词器、训练状态和配置
        checkpoint_dir = self.config.output_dir / checkpoint_name  # 检查点目录路径
        checkpoint_dir.mkdir(parents=True, exist_ok=True)  # 创建检查点目录

        # 保存模型和 tokenizer
        self.model.save_pretrained(checkpoint_dir)  # 保存模型权重到检查点目录
        self.tokenizer.save_pretrained(checkpoint_dir)  # 保存分词器到检查点目录

        # 保存训练状态
        torch.save({  # 保存训练状态字典
            'epoch': self.start_epoch,  # 当前epoch
            'global_step': self.global_step,  # 全局步数
            'best_val_loss': self.best_val_loss,  # 最佳验证损失
            'optimizer': self.optimizer.state_dict(),  # 优化器状态（支持断点续训）
            'scheduler': self.scheduler.state_dict(),  # 调度器状态
        }, checkpoint_dir / 'trainer_state.pt')  # 保存到trainer_state.pt

        # 保存自定义配置
        with open(checkpoint_dir / 'config.json', 'w', encoding='utf-8') as f:  # 以写入模式打开配置文件
            json.dump({  # 序列化配置字典
                'model_name': self.config.model_name,  # 模型名称
                'num_emotions': self.config.num_emotions,  # 情感类别数
                'num_intents': self.config.num_intents,  # 意图类别数
                'best_val_loss': self.best_val_loss,  # 最佳验证损失
                'global_step': self.global_step,  # 全局步数
            }, f, ensure_ascii=False, indent=2)  # 写入JSON文件

        # 关键修复：保存 BERT 原始配置，确保加载时 vocab 大小一致
        from transformers import BertConfig  # 延迟导入BERT配置类
        bert_config = BertConfig.from_pretrained(self.config.model_name)  # 从预训练模型加载原始BERT配置
        bert_config.save_pretrained(checkpoint_dir)  # 保存BERT原始配置到检查点目录

        self.logger.info(f"Checkpoint saved: {checkpoint_dir}")  # 记录检查点保存位置

    def train(self):  # 完整训练流程
        """完整训练流程"""  # 遍历所有epoch进行训练、验证、保存
        self.logger.info("Starting training...")  # 记录训练开始
        self.logger.info(f"Device: {self.config.device}")  # 记录设备
        self.logger.info(f"Epochs: {self.config.num_epochs}")  # 记录训练轮数
        self.logger.info(f"Batch size: {self.config.batch_size}")  # 记录批大小
        self.logger.info(f"Learning rate: {self.config.learning_rate}")  # 记录学习率
        self.logger.info(f"Classifier dropout: {self.config.classifier_dropout}")  # 记录分类头dropout
        self.logger.info(f"BERT dropout: {self.config.bert_dropout}")  # 记录BERT内部dropout
        self.logger.info(f"Emotion loss weight: {self.config.emotion_loss_weight}")  # 记录情感损失权重
        self.logger.info(f"Intent loss weight: {self.config.intent_loss_weight}")  # 记录意图损失权重
        self.logger.info(f"Label smoothing: {self.config.label_smoothing}")  # 记录标签平滑系数

        for epoch in range(self.start_epoch, self.config.num_epochs):  # 遍历每个epoch
            self.logger.info(f"\n{'='*50}")  # 打印分隔线
            self.logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")  # 记录当前epoch
            self.logger.info(f"{'='*50}")  # 打印分隔线

            # 训练
            train_metrics = self.train_epoch(epoch)  # 训练一个epoch

            # 记录epoch级别的训练指标
            self.writer.add_scalar('Epoch/Train_Loss', train_metrics['loss'], epoch)  # TensorBoard记录epoch损失
            self.writer.add_scalar('Epoch/Train_Emotion_Acc', train_metrics['emotion_acc'], epoch)  # 记录情感准确率
            self.writer.add_scalar('Epoch/Train_Intent_Acc', train_metrics['intent_acc'], epoch)  # 记录意图准确率

            self.logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "  # 记录训练损失
                           f"Emo Acc: {train_metrics['emotion_acc']:.3f}, "  # 记录情感准确率
                           f"Int Acc: {train_metrics['intent_acc']:.3f}")  # 记录意图准确率

            # Early stopping
            if self.early_stopping.early_stop:  # 检查是否已触发早停
                self.logger.info("Early stopping triggered!")  # 记录早停信息
                break  # 退出训练循环

            # 保存epoch检查点
            self.save_checkpoint(f"checkpoint-epoch-{epoch + 1}")  # 保存当前epoch的检查点

        # 保存最终模型
        self.save_checkpoint("final_model")  # 训练结束后保存最终模型
        self.logger.info("Training completed!")  # 记录训练完成

        # 关闭TensorBoard
        self.writer.close()  # 关闭TensorBoard写入器，刷新缓冲区


def main():  # 主函数入口
    """主函数"""  # 创建配置并启动训练
    config = TrainingConfig()  # 使用默认配置创建配置实例

    print("="*50)  # 打印分隔线
    print("FUSE Multi-Task Learning Training")  # 打印项目标题
    print("="*50)  # 打印分隔线
    print(f"Model: {config.model_name}")  # 打印模型名称
    print(f"Device: {config.device}")  # 打印设备
    print(f"Data directory: {config.data_dir}")  # 打印数据目录
    print(f"Output directory: {config.output_dir}")  # 打印输出目录
    print(f"Log directory: {config.log_dir}")  # 打印日志目录
    print(f"TensorBoard directory: {config.tensorboard_dir}")  # 打印TensorBoard目录
    print("="*50)  # 打印分隔线

    trainer = Trainer(config)  # 创建训练器实例
    trainer.train()  # 启动训练流程


if __name__ == "__main__":  # 脚本直接运行时执行
    main()  # 调用主函数
