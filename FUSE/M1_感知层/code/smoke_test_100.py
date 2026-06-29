"""
Smoke Test: 100条数据跑通完整训练流程
最小化配置：1 epoch, batch_size=8, 快速验证全流程
"""

import os
from dotenv import load_dotenv
load_dotenv()
import sys
from pathlib import Path

# 必须在导入transformers之前设置镜像
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import torch
import json
from tqdm import tqdm
from torch.utils.data import DataLoader
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
import logging

# 添加src目录到路径
sys.path.append(str(Path(__file__).parent / "src"))

from src.model import MTLBertModel, create_model
from src.dataset import MTLDataset, MTLDataCollator


def setup_logging(log_dir: Path) -> logging.Logger:
    """设置日志"""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "smoke_test.log"

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def verify_checkpoint(checkpoint_dir: Path, logger: logging.Logger):
    """验证checkpoint文件完整性"""
    required_files = ['model_config.json', 'pytorch_model.bin', 'tokenizer_config.json', 'vocab.txt']
    checkpoint_files = list(checkpoint_dir.glob("*"))

    logger.info(f"Checkpoint 目录: {checkpoint_dir}")
    logger.info(f"生成的文件数: {len(checkpoint_files)}")

    for file in checkpoint_files:
        logger.info(f"  - {file.name} ({file.stat().st_size / 1024:.1f} KB)")

    # 检查关键文件
    file_names = [f.name for f in checkpoint_files]
    missing = [f for f in required_files if f not in file_names]

    if missing:
        logger.warning(f"缺少关键文件: {missing}")
    else:
        logger.info("✓ 所有关键文件完整")

    return len(checkpoint_files) >= 3  # 至少有模型、config、tokenizer


def run_smoke_test():
    """运行smoke test"""

    # 路径配置
    project_root = Path(__file__).parent
    data_dir = project_root / "data" / "processed"
    log_dir = project_root / "logs" / "smoke_test"
    checkpoint_dir = project_root / "checkpoints" / "smoke_test"
    tensorboard_dir = project_root / "logs" / "tensorboard" / "smoke_test"

    logger = setup_logging(log_dir)
    logger.info("="*60)
    logger.info("SMOKE TEST - 100条数据验证完整训练流程")
    logger.info("="*60)

    # 设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"使用设备: {device}")

    # 加载tokenizer和模型
    model_name = "bert-base-chinese"
    logger.info(f"加载模型: {model_name}")

    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = create_model(
        model_name=model_name,
        num_emotions=6,
        num_intents=13,
        device=device,
        classifier_dropout=0.2,
        bert_dropout=0.1,
    )
    logger.info(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 加载数据
    train_file = data_dir / "train_100.jsonl"
    val_file = data_dir / "val_20.jsonl"

    if not train_file.exists():
        logger.error(f"训练文件不存在: {train_file}")
        return False

    logger.info(f"加载训练数据: {train_file} (100条)")
    logger.info(f"加载验证数据: {val_file} (20条)")

    train_dataset = MTLDataset(jsonl_path=train_file, rare_state_ids={0})
    val_dataset = MTLDataset(jsonl_path=val_file, rare_state_ids={0})

    logger.info(f"训练样本数: {len(train_dataset)}")
    logger.info(f"验证样本数: {len(val_dataset)}")

    # DataLoader
    collator = MTLDataCollator(tokenizer, max_len=128)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collator)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collator)

    logger.info(f"训练批次数/epoch: {len(train_loader)}")
    logger.info(f"验证批次数: {len(val_loader)}")

    # 优化器
    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(train_loader) * 1  # 1 epoch
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=10, num_training_steps=total_steps)

    # TensorBoard
    writer = SummaryWriter(tensorboard_dir)

    # 损失函数
    emotion_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)
    intent_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=0.1)

    # 训练 1 个 epoch
    model.train()
    total_loss = 0
    total_emotion_correct = 0
    total_intent_correct = 0
    total_emotion_samples = 0
    total_intent_samples = 0

    logger.info("\n开始训练 (1 epoch)...")
    progress_bar = tqdm(train_loader, desc="Training")

    for step, batch in enumerate(progress_bar):
        optimizer.zero_grad()

        # 前向
        outputs = model(
            input_ids=batch['input_ids'].to(device),
            attention_mask=batch['attention_mask'].to(device),
        )

        # 计算损失
        emotion_loss = emotion_loss_fct(
            outputs['emotion_logits'].view(-1, 6),
            batch['emotion_label'].view(-1).to(device)
        )
        intent_loss = intent_loss_fct(
            outputs['intent_logits'].view(-1, 13),
            batch['intent_label'].view(-1).to(device)
        )
        loss = emotion_loss * 0.5 + intent_loss * 0.5

        # 反向
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        # 统计
        total_loss += loss.item()

        # 准确率计算
        emotion_preds = outputs['emotion_logits'].argmax(dim=-1)
        intent_preds = outputs['intent_logits'].argmax(dim=-1)

        valid_mask = batch['emotion_label'].to(device) != -100
        total_emotion_correct += (emotion_preds[valid_mask] == batch['emotion_label'].to(device)[valid_mask]).sum().item()
        total_emotion_samples += valid_mask.sum().item()

        valid_mask = batch['intent_label'].to(device) != -100
        total_intent_correct += (intent_preds[valid_mask] == batch['intent_label'].to(device)[valid_mask]).sum().item()
        total_intent_samples += valid_mask.sum().item()

        # 日志
        if step % 5 == 0:
            writer.add_scalar('Train/Step_Loss', loss.item(), step)
            progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

    avg_loss = total_loss / len(train_loader)
    emotion_acc = total_emotion_correct / max(total_emotion_samples, 1)
    intent_acc = total_intent_correct / max(total_intent_samples, 1)

    logger.info(f"\n训练完成 - Loss: {avg_loss:.4f}, Emo Acc: {emotion_acc:.3f}, Int Acc: {intent_acc:.3f}")

    # 验证
    logger.info("\n开始验证...")
    model.eval()
    val_loss = 0
    val_emotion_correct = 0
    val_intent_correct = 0
    val_emotion_samples = 0
    val_intent_samples = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            outputs = model(
                input_ids=batch['input_ids'].to(device),
                attention_mask=batch['attention_mask'].to(device),
            )

            emotion_loss = emotion_loss_fct(
                outputs['emotion_logits'].view(-1, 6),
                batch['emotion_label'].view(-1).to(device)
            )
            intent_loss = intent_loss_fct(
                outputs['intent_logits'].view(-1, 13),
                batch['intent_label'].view(-1).to(device)
            )
            loss = emotion_loss * 0.5 + intent_loss * 0.5
            val_loss += loss.item()

            # 准确率
            emotion_preds = outputs['emotion_logits'].argmax(dim=-1)
            intent_preds = outputs['intent_logits'].argmax(dim=-1)

            valid_mask = batch['emotion_label'].to(device) != -100
            val_emotion_correct += (emotion_preds[valid_mask] == batch['emotion_label'].to(device)[valid_mask]).sum().item()
            val_emotion_samples += valid_mask.sum().item()

            valid_mask = batch['intent_label'].to(device) != -100
            val_intent_correct += (intent_preds[valid_mask] == batch['intent_label'].to(device)[valid_mask]).sum().item()
            val_intent_samples += valid_mask.sum().item()

    avg_val_loss = val_loss / len(val_loader)
    val_emotion_acc = val_emotion_correct / max(val_emotion_samples, 1)
    val_intent_acc = val_intent_correct / max(val_intent_samples, 1)

    logger.info(f"验证完成 - Loss: {avg_val_loss:.4f}, Emo Acc: {val_emotion_acc:.3f}, Int Acc: {val_intent_acc:.3f}")

    # 保存checkpoint
    logger.info("\n保存checkpoint...")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 保存模型和tokenizer（使用save_pretrained方法）
    model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)

    # 保存自定义配置
    model_config = {
        "model_name": model_name,
        "num_emotions": 6,
        "num_intents": 13,
        "classifier_dropout": 0.2,
        "bert_dropout": 0.1,
    }
    with open(checkpoint_dir / "model_config.json", 'w', encoding='utf-8') as f:
        json.dump(model_config, f, ensure_ascii=False, indent=2)

    # 验证checkpoint
    checkpoint_ok = verify_checkpoint(checkpoint_dir, logger)

    writer.close()

    logger.info("\n" + "="*60)
    if checkpoint_ok:
        logger.info("✓ SMOKE TEST 通过 - 完整流程验证成功")
        logger.info(f"✓ Checkpoint 已保存: {checkpoint_dir}")
        logger.info(f"✓ 日志已保存: {log_dir}")
        logger.info(f"✓ TensorBoard: {tensorboard_dir}")
    else:
        logger.error("✗ SMOKE TEST 失败 - checkpoint 不完整")
    logger.info("="*60)

    return checkpoint_ok


if __name__ == "__main__":
    success = run_smoke_test()
    sys.exit(0 if success else 1)
