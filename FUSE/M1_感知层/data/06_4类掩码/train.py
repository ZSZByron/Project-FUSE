"""
4类掩码方案训练脚本 — 意图4分类 + 情感3分类 MTL
=================================================
与 FUSE/train.py 架构完全一致，仅修改引入路径指向本地文件夹。
- 意图: 4类(投诉/咨询/建议/表扬)，其它=-100掩码
- 情感: 3类粗粒度(正面/中性/负面)
- 损失: CrossEntropyLoss(ignore_index=-100)，掩码样本仅贡献情感Loss

运行: cd H:\AI chat\FUSE\4类掩码 && python train.py
"""

import os
from dotenv import load_dotenv
load_dotenv()
import sys

# 必须在导入transformers之前设置镜像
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

# 添加src目录到路径（指向本文件夹内的src/）
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR / "src"))

from src.model import MTLBertModel, create_model
from src.dataset import MTLDataset, MTLDataCollator
from configs.training_config import TrainingConfig


def setup_logging(log_dir: Path) -> logging.Logger:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"training_{os.getpid()}.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    return logging.getLogger(__name__)


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def compute_metrics(preds: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    mask = labels != -100
    valid_preds = preds[mask]
    valid_labels = labels[mask]

    if len(valid_labels) == 0:
        return {"accuracy": 0.0, "f1_macro": 0.0, "precision_macro": 0.0, "recall_macro": 0.0}

    accuracy = (valid_preds == valid_labels).mean()
    metrics = {"accuracy": float(accuracy)}

    try:
        from sklearn.metrics import f1_score, precision_score, recall_score
        metrics["f1_macro"] = float(f1_score(valid_labels, valid_preds, average="macro", zero_division=0))
        metrics["precision_macro"] = float(precision_score(valid_labels, valid_preds, average="macro", zero_division=0))
        metrics["recall_macro"] = float(recall_score(valid_labels, valid_preds, average="macro", zero_division=0))
    except ImportError:
        pass

    return metrics


class EarlyStopping:

    def __init__(self, patience: int = 5, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        import math
        if math.isnan(val_loss) or math.isinf(val_loss):
            return False

        if self.best_score is None:
            self.best_score = val_loss
            return False

        if val_loss < self.best_score - self.min_delta:
            self.best_score = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class Trainer:

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.logger = setup_logging(config.log_dir)
        self.set_seed()

        self.logger.info(f"Loading model: {config.model_name}")
        self.model = create_model(
            model_name=config.model_name,
            num_emotions=config.num_emotions,
            num_intents=config.num_intents,
            device=config.device,
            classifier_dropout=config.classifier_dropout,
            bert_dropout=config.bert_dropout,
        )
        self.tokenizer = BertTokenizer.from_pretrained(config.model_name)

        self.logger.info("Loading datasets...")
        self.train_dataset = self._load_dataset(config.data_dir / config.train_file)
        self.val_dataset = self._load_dataset(config.data_dir / config.val_file)

        self.collator = MTLDataCollator(self.tokenizer, config.max_seq_length)

        sample_weights = self._compute_sample_weights(config.data_dir / config.train_file)

        if sample_weights is not None:
            weighted_sampler = WeightedRandomSampler(
                weights=sample_weights.tolist(),
                num_samples=len(sample_weights),
                replacement=True
            )
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=config.batch_size,
                sampler=weighted_sampler,
                collate_fn=self.collator
            )
            self.logger.info("Using WeightedRandomSampler for training data")
        else:
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=config.batch_size,
                shuffle=True,
                collate_fn=self.collator
            )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=self.collator
        )

        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )

        total_steps = len(self.train_loader) * config.num_epochs // config.gradient_accumulation_steps
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=total_steps
        )

        self.writer = SummaryWriter(config.tensorboard_dir)

        self.early_stopping = EarlyStopping(
            patience=config.early_stopping_patience,
            min_delta=config.min_delta
        )

        self.global_step = 0
        self.best_val_loss = float('inf')
        self.start_epoch = 0

        self.intent_class_weights = self._compute_class_weights(config.data_dir / config.train_file)

        self.logger.info(f"Training samples: {len(self.train_dataset)}")
        self.logger.info(f"Validation samples: {len(self.val_dataset)}")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

    def set_seed(self):
        set_seed(self.config.seed)

    def _load_dataset(self, jsonl_path: Path) -> MTLDataset:
        return MTLDataset(
            jsonl_path=jsonl_path,
            rare_state_ids=self.config.rare_state_ids
        )

    def _compute_class_weights(self, jsonl_path: Path) -> Optional[torch.Tensor]:
        if not self.config.use_class_weight:
            return None

        intent_counts = Counter()
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    intent_id = data.get('intent_id', -100)
                    if intent_id != -100:
                        intent_counts[intent_id] += 1

        if not intent_counts:
            self.logger.warning("No valid intent labels found for class weight computation")
            return None

        total = sum(intent_counts.values())
        num_classes = self.config.num_intents

        weights = torch.zeros(num_classes, dtype=torch.float32)
        for i in range(num_classes):
            count = intent_counts.get(i, 0)
            if count > 0:
                weights[i] = total / (num_classes * count)
            else:
                weights[i] = 1.0

        self.logger.info(f"Class weights computed: {weights.tolist()}")
        self.logger.info(f"Intent distribution: {dict(intent_counts)}")

        return weights.to(self.config.device)

    def _compute_sample_weights(self, jsonl_path: Path) -> Optional[torch.Tensor]:
        if not self.config.use_weighted_sampling:
            return None

        intent_counts = Counter()
        samples = []

        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    intent_id = data.get('intent_id', -100)
                    samples.append(intent_id)
                    if intent_id != -100:
                        intent_counts[intent_id] += 1

        if not intent_counts:
            self.logger.warning("No valid intent labels found for sample weight computation")
            return None

        total = sum(intent_counts.values())
        num_classes = self.config.num_intents
        class_weights = {}
        for i in range(num_classes):
            count = intent_counts.get(i, 0)
            if count > 0:
                class_weights[i] = total / (num_classes * count)
            else:
                class_weights[i] = 1.0

        sample_weights = []
        for intent_id in samples:
            if intent_id != -100:
                sample_weights.append(class_weights.get(intent_id, 1.0))
            else:
                sample_weights.append(1.0)

        return torch.tensor(sample_weights, dtype=torch.float32)

    def _compute_loss(self, outputs: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        emotion_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=self.config.label_smoothing)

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

        total_loss = emotion_loss * self.config.emotion_loss_weight + intent_loss * self.config.intent_loss_weight

        return total_loss

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0
        total_emotion_correct = 0
        total_intent_correct = 0
        total_emotion_samples = 0
        total_intent_samples = 0

        progress_bar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for step, batch in enumerate(progress_bar):
            batch = {k: v.to(self.config.device) for k, v in batch.items()}

            outputs = self.model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
            )

            loss = self._compute_loss(outputs, batch)
            total_loss += loss.item()

            if self.config.gradient_accumulation_steps > 1:
                loss = loss / self.config.gradient_accumulation_steps

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)

            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

            with torch.no_grad():
                emotion_preds = torch.argmax(outputs['emotion_logits'], dim=-1)
                intent_preds = torch.argmax(outputs['intent_logits'], dim=-1)

                emotion_mask = batch['emotion_label'] != -100
                intent_mask = batch['intent_label'] != -100

                if emotion_mask.any():
                    total_emotion_correct += (emotion_preds[emotion_mask] == batch['emotion_label'][emotion_mask]).sum().item()
                    total_emotion_samples += emotion_mask.sum().item()

                if intent_mask.any():
                    total_intent_correct += (intent_preds[intent_mask] == batch['intent_label'][intent_mask]).sum().item()
                    total_intent_samples += intent_mask.sum().item()

            if self.global_step % self.config.logging_steps == 0:
                avg_loss = total_loss / (step + 1)
                emotion_acc = total_emotion_correct / max(total_emotion_samples, 1)
                intent_acc = total_intent_correct / max(total_intent_samples, 1)

                self.writer.add_scalar('Train/Loss', avg_loss, self.global_step)
                self.writer.add_scalar('Train/Emotion_Acc', emotion_acc, self.global_step)
                self.writer.add_scalar('Train/Intent_Acc', intent_acc, self.global_step)

                progress_bar.set_postfix({
                    'loss': f'{avg_loss:.4f}',
                    'emo_acc': f'{emotion_acc:.3f}',
                    'int_acc': f'{intent_acc:.3f}'
                })

            if self.global_step % self.config.save_steps == 0:
                self.save_checkpoint(f"checkpoint-step-{self.global_step}")

            if self.global_step % self.config.eval_steps == 0:
                val_metrics = self.validate()
                self.logger.info(f"Step {self.global_step} - Val Loss: {val_metrics['loss']:.4f}, "
                               f"Emo Acc: {val_metrics['emotion_acc']:.3f}, "
                               f"Int Acc: {val_metrics['intent_acc']:.3f}, "
                               f"Emo F1: {val_metrics.get('emotion_f1', 0.0):.3f}, "
                               f"Int F1: {val_metrics.get('intent_f1', 0.0):.3f}")

                if self.early_stopping(val_metrics['loss']):
                    self.logger.info("Early stopping triggered!")
                    return {
                        'loss': total_loss / len(self.train_loader),
                        'emotion_acc': total_emotion_correct / max(total_emotion_samples, 1),
                        'intent_acc': total_intent_correct / max(total_intent_samples, 1)
                    }

                if val_metrics['loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['loss']
                    self.save_checkpoint("mtl_best")

        return {
            'loss': total_loss / len(self.train_loader),
            'emotion_acc': total_emotion_correct / max(total_emotion_samples, 1),
            'intent_acc': total_intent_correct / max(total_intent_samples, 1)
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        total_loss = 0
        total_emotion_correct = 0
        total_intent_correct = 0
        total_emotion_samples = 0
        total_intent_samples = 0

        all_emotion_preds = []
        all_emotion_labels = []
        all_intent_preds = []
        all_intent_labels = []

        for batch in tqdm(self.val_loader, desc="Validation", leave=False):
            batch = {k: v.to(self.config.device) for k, v in batch.items()}

            outputs = self.model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
            )

            loss = self._compute_loss(outputs, batch)
            total_loss += loss.item()

            emotion_preds = torch.argmax(outputs['emotion_logits'], dim=-1)
            intent_preds = torch.argmax(outputs['intent_logits'], dim=-1)

            emotion_mask = batch['emotion_label'] != -100
            intent_mask = batch['intent_label'] != -100

            if emotion_mask.any():
                total_emotion_correct += (emotion_preds[emotion_mask] == batch['emotion_label'][emotion_mask]).sum().item()
                total_emotion_samples += emotion_mask.sum().item()
                all_emotion_preds.append(emotion_preds[emotion_mask].cpu().numpy())
                all_emotion_labels.append(batch['emotion_label'][emotion_mask].cpu().numpy())

            if intent_mask.any():
                total_intent_correct += (intent_preds[intent_mask] == batch['intent_label'][intent_mask]).sum().item()
                total_intent_samples += intent_mask.sum().item()
                all_intent_preds.append(intent_preds[intent_mask].cpu().numpy())
                all_intent_labels.append(batch['intent_label'][intent_mask].cpu().numpy())

        emotion_f1_metrics = compute_metrics(
            np.concatenate(all_emotion_preds), np.concatenate(all_emotion_labels)
        ) if all_emotion_preds else {"accuracy": 0.0, "f1_macro": 0.0}

        intent_f1_metrics = compute_metrics(
            np.concatenate(all_intent_preds), np.concatenate(all_intent_labels)
        ) if all_intent_preds else {"accuracy": 0.0, "f1_macro": 0.0}

        return {
            'loss': total_loss / len(self.val_loader),
            'emotion_acc': total_emotion_correct / max(total_emotion_samples, 1),
            'intent_acc': total_intent_correct / max(total_intent_samples, 1),
            'emotion_f1': emotion_f1_metrics.get('f1_macro', 0.0),
            'intent_f1': intent_f1_metrics.get('f1_macro', 0.0),
        }

    def save_checkpoint(self, checkpoint_name: str):
        checkpoint_dir = self.config.output_dir / checkpoint_name
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

        torch.save({
            'epoch': self.start_epoch,
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict(),
        }, checkpoint_dir / 'trainer_state.pt')

        with open(checkpoint_dir / 'config.json', 'w', encoding='utf-8') as f:
            json.dump({
                'model_name': self.config.model_name,
                'num_emotions': self.config.num_emotions,
                'num_intents': self.config.num_intents,
                'best_val_loss': self.best_val_loss,
                'global_step': self.global_step,
            }, f, ensure_ascii=False, indent=2)

        from transformers import BertConfig
        bert_config = BertConfig.from_pretrained(self.config.model_name)
        bert_config.save_pretrained(checkpoint_dir)

        self.logger.info(f"Checkpoint saved: {checkpoint_dir}")

    def train(self):
        self.logger.info("Starting training... (4类掩码方案)")
        self.logger.info(f"Device: {self.config.device}")
        self.logger.info(f"Epochs: {self.config.num_epochs}")
        self.logger.info(f"Batch size: {self.config.batch_size}")
        self.logger.info(f"Learning rate: {self.config.learning_rate}")
        self.logger.info(f"Classifier dropout: {self.config.classifier_dropout}")
        self.logger.info(f"BERT dropout: {self.config.bert_dropout}")
        self.logger.info(f"Emotion loss weight: {self.config.emotion_loss_weight}")
        self.logger.info(f"Intent loss weight: {self.config.intent_loss_weight}")
        self.logger.info(f"Label smoothing: {self.config.label_smoothing}")
        self.logger.info(f"Intent classes: 4 (投诉/咨询/建议/表扬), 其它 masked as -100")
        self.logger.info(f"Emotion classes: 3 (正面/中性/负面) — coarse-grained")

        for epoch in range(self.start_epoch, self.config.num_epochs):
            self.logger.info(f"\n{'='*50}")
            self.logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            self.logger.info(f"{'='*50}")

            train_metrics = self.train_epoch(epoch)

            self.writer.add_scalar('Epoch/Train_Loss', train_metrics['loss'], epoch)
            self.writer.add_scalar('Epoch/Train_Emotion_Acc', train_metrics['emotion_acc'], epoch)
            self.writer.add_scalar('Epoch/Train_Intent_Acc', train_metrics['intent_acc'], epoch)

            self.logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                           f"Emo Acc: {train_metrics['emotion_acc']:.3f}, "
                           f"Int Acc: {train_metrics['intent_acc']:.3f}")

            if self.early_stopping.early_stop:
                self.logger.info("Early stopping triggered!")
                break

            self.save_checkpoint(f"checkpoint-epoch-{epoch + 1}")

        self.save_checkpoint("final_model")
        self.logger.info("Training completed!")

        self.writer.close()


def main():
    config = TrainingConfig()

    print("=" * 50)
    print("FUSE 4类掩码方案 - Multi-Task Learning Training")
    print("=" * 50)
    print(f"Model: {config.model_name}")
    print(f"Device: {config.device}")
    print(f"Data directory: {config.data_dir}")
    print(f"Output directory: {config.output_dir}")
    print(f"Log directory: {config.log_dir}")
    print(f"Intent classes: 4 (投诉/咨询/建议/表扬)")
    print(f"Emotion classes: 3 (正面/中性/负面)")
    print(f"Masked class: 其它 → -100 (ignore_index)")
    print("=" * 50)

    trainer = Trainer(config)
    trainer.train()


if __name__ == "__main__":
    main()
