"""
完整测试一轮训练流程 - 验证数据读取、前向传播、反向传播、参数更新
"""

import os
from dotenv import load_dotenv
load_dotenv()
import sys
import torch
from pathlib import Path

# 设置HF镜像
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

# Windows终端UTF-8输出支持
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

sys.path.append(str(Path(__file__).parent / "src"))

from transformers import BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import MTLDataset, MTLDataCollator
from src.model import create_model
from configs.training_config import TrainingConfig

def test_full_training_step():
    """测试完整的训练步骤"""

    print("="*80)
    print("完整测试一轮训练流程")
    print("="*80)

    # 配置
    config = TrainingConfig()

    # 检查设备
    print(f"\n设备: {config.device}")
    if config.device == "cuda":
        print(f"GPU名称: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # 创建数据集
    print(f"\n[1/6] 创建数据集...")
    train_dataset = MTLDataset(
        jsonl_path=config.data_dir / config.train_file,
        rare_state_ids=config.rare_state_ids
    )
    val_dataset = MTLDataset(
        jsonl_path=config.data_dir / config.val_file,
        rare_state_ids=config.rare_state_ids
    )
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")

    # 创建tokenizer
    print(f"\n[2/6] 创建Tokenizer...")
    tokenizer = BertTokenizer.from_pretrained(config.model_name)
    print(f"  词表大小: {len(tokenizer)}")

    # 创建DataLoader
    print(f"\n[3/6] 创建DataLoader...")
    collator = MTLDataCollator(tokenizer, config.max_seq_length)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collator
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collator
    )
    print(f"  训练批次数: {len(train_loader)}")
    print(f"  验证批次数: {len(val_loader)}")

    # 创建模型
    print(f"\n[4/6] 创建模型...")
    model = create_model(
        model_name=config.model_name,
        num_emotions=config.num_emotions,
        num_intents=config.num_intents,
        device=config.device,
        classifier_dropout=config.classifier_dropout,
        bert_dropout=config.bert_dropout,
    )
    model.train()
    print(f"  模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 创建优化器
    print(f"\n[5/6] 创建优化器和学习率调度器...")
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    total_steps = len(train_loader) * config.num_epochs // config.gradient_accumulation_steps
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=config.warmup_steps,
        num_training_steps=total_steps
    )
    print(f"  总训练步数: {total_steps}")
    print(f"  学习率: {config.learning_rate}")
    print(f"  预热步数: {config.warmup_steps}")

    # 测试训练步骤
    print(f"\n[6/6] 测试训练步骤...")
    print(f"  将执行3个batch的完整训练流程")

    emotion_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=config.label_smoothing)
    intent_loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=config.label_smoothing)

    model.train()
    total_loss = 0
    total_emotion_correct = 0
    total_intent_correct = 0
    total_emotion_samples = 0
    total_intent_samples = 0

    progress_bar = tqdm(enumerate(train_loader), total=3, desc="Training steps")

    for step, batch in progress_bar:
        if step >= 3:
            break

        # 移动到设备
        batch = {k: v.to(config.device) for k, v in batch.items()}

        # 前向传播
        outputs = model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
        )

        # 计算损失
        emotion_loss = emotion_loss_fct(
            outputs['emotion_logits'].view(-1, config.num_emotions),
            batch['emotion_label'].view(-1)
        )
        intent_loss = intent_loss_fct(
            outputs['intent_logits'].view(-1, config.num_intents),
            batch['intent_label'].view(-1)
        )
        total_loss_batch = emotion_loss * config.emotion_loss_weight + intent_loss * config.intent_loss_weight

        total_loss += total_loss_batch.item()

        # 反向传播
        if config.gradient_accumulation_steps > 1:
            total_loss_batch = total_loss_batch / config.gradient_accumulation_steps

        total_loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)

        # 更新参数
        if (step + 1) % config.gradient_accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # 计算准确率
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

        # 更新进度条
        avg_loss = total_loss / (step + 1)
        emotion_acc = total_emotion_correct / max(total_emotion_samples, 1)
        intent_acc = total_intent_correct / max(total_intent_samples, 1)

        progress_bar.set_postfix({
            'loss': f'{avg_loss:.4f}',
            'emo_acc': f'{emotion_acc:.3f}',
            'int_acc': f'{intent_acc:.3f}'
        })

    # 输出结果
    print(f"\n{'='*80}")
    print(f"训练步骤测试完成")
    print(f"{'='*80}")
    print(f"  执行步数: 3")
    print(f"  平均损失: {total_loss / 3:.4f}")
    print(f"  情感准确率: {total_emotion_correct / max(total_emotion_samples, 1):.3f}")
    print(f"  意图准确率: {total_intent_correct / max(total_intent_samples, 1):.3f}")
    print(f"  有效情感样本: {total_emotion_samples}")
    print(f"  有效意图样本: {total_intent_samples}")
    print(f"  当前学习率: {scheduler.get_last_lr()[0]:.2e}")

    # 检查梯度
    has_grad = False
    for name, param in model.named_parameters():
        if param.grad is not None and param.grad.abs().sum() > 0:
            has_grad = True
            break

    print(f"  梯度正常: {'是' if has_grad else '否'}")

    # 内存使用
    if config.device == "cuda":
        print(f"  GPU内存使用: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    print(f"\n[SUCCESS] 训练流程测试通过！")

if __name__ == "__main__":
    try:
        test_full_training_step()
        print("\n[SUCCESS] 所有测试通过！")
    except Exception as e:
        print(f"\n[ERROR] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
