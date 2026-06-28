"""
测试单轮训练流程，验证数据读取是否正常
"""

import os
from dotenv import load_dotenv
load_dotenv()
import sys
import torch
import json
from pathlib import Path

# Windows终端UTF-8输出支持
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 设置HF镜像
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

sys.path.append(str(Path(__file__).parent / "src"))

from transformers import BertTokenizer
from src.dataset import MTLDataset, MTLDataCollator
from torch.utils.data import DataLoader
from configs.training_config import TrainingConfig

def test_single_batch():
    """测试读取一个batch的数据"""

    print("="*60)
    print("测试单轮训练数据读取")
    print("="*60)

    # 加载配置
    config = TrainingConfig()

    # 检查数据文件
    train_path = config.data_dir / config.train_file
    val_path = config.data_dir / config.val_file

    print(f"\n[OK] 数据文件存在性检查:")
    print(f"  训练集: {train_path} - {'存在' if train_path.exists() else '不存在'}")
    print(f"  验证集: {val_path} - {'存在' if val_path.exists() else '不存在'}")

    if not train_path.exists() or not val_path.exists():
        print("\n[ERROR] 数据文件缺失，无法继续测试")
        return False

    # 创建数据集
    print(f"\n[OK] 创建数据集:")
    try:
        train_dataset = MTLDataset(
            jsonl_path=train_path,
            rare_state_ids=config.rare_state_ids
        )
        print(f"  训练集样本数: {len(train_dataset)}")

        val_dataset = MTLDataset(
            jsonl_path=val_path,
            rare_state_ids=config.rare_state_ids
        )
        print(f"  验证集样本数: {len(val_dataset)}")
    except Exception as e:
        print(f"\n[ERROR] 数据集创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 检查第一条数据
    print(f"\n✓ 检查第一条样本:")
    try:
        first_sample = train_dataset[0]
        print(f"  文本: {first_sample['text'][:50]}...")
        print(f"  emotion_label: {first_sample['emotion_label']}")
        print(f"  intent_label: {first_sample['intent_label']}")
        print(f"  state_id: {first_sample['state_id']}")
        print(f"  数据编号: {first_sample['数据编号']}")
    except Exception as e:
        print(f"\n❌ 读取样本失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 创建tokenizer和collator
    print(f"\n✓ 创建Tokenizer:")
    try:
        tokenizer = BertTokenizer.from_pretrained(config.model_name)
        print(f"  词表大小: {len(tokenizer)}")
    except Exception as e:
        print(f"\n❌ Tokenizer加载失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 创建DataLoader
    print(f"\n✓ 创建DataLoader (batch_size=2):")
    try:
        collator = MTLDataCollator(tokenizer, config.max_seq_length)
        train_loader = DataLoader(
            train_dataset,
            batch_size=2,
            shuffle=False,  # 不打乱，便于调试
            collate_fn=collator
        )
        print(f"  Batch数量: {len(train_loader)}")
    except Exception as e:
        print(f"\n❌ DataLoader创建失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 测试读取一个batch
    print(f"\n✓ 读取第一个batch:")
    try:
        batch = next(iter(train_loader))

        print(f"  Batch keys: {list(batch.keys())}")
        print(f"  input_ids shape: {batch['input_ids'].shape}")
        print(f"  attention_mask shape: {batch['attention_mask'].shape}")
        print(f"  emotion_label shape: {batch['emotion_label'].shape}")
        print(f"  intent_label shape: {batch['intent_label'].shape}")
        print(f"  state_id shape: {batch['state_id'].shape}")

        # 检查数据内容
        print(f"\n  第一个样本的token IDs (前20个):")
        print(f"    {batch['input_ids'][0][:20].tolist()}")

        # 检查标签值
        print(f"\n  标签值:")
        print(f"    emotion_label: {batch['emotion_label'].tolist()}")
        print(f"    intent_label: {batch['intent_label'].tolist()}")

        # 检查是否有-100（掩码标签）
        has_masked = (batch['emotion_label'] == -100).any() or (batch['intent_label'] == -100).any()
        print(f"    含-100掩码标签: {'是' if has_masked else '否'}")

        # 检查设备移动
        print(f"\n  移动到设备 ({config.device}):")
        batch = {k: v.to(config.device) for k, v in batch.items()}
        print(f"    input_ids device: {batch['input_ids'].device}")

    except Exception as e:
        print(f"\n❌ Batch读取失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 测试模型前向传播（如果可能）
    print(f"\n✓ 测试模型前向传播:")
    try:
        from src.model import create_model
        model = create_model(
            model_name=config.model_name,
            num_emotions=config.num_emotions,
            num_intents=config.num_intents,
            device=config.device,
            classifier_dropout=config.classifier_dropout,
            bert_dropout=config.bert_dropout,
        )

        model.eval()  # 评估模式

        with torch.no_grad():
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
            )

            print(f"  emotion_logits shape: {outputs['emotion_logits'].shape}")
            print(f"  intent_logits shape: {outputs['intent_logits'].shape}")

            # 检查预测结果
            emotion_preds = torch.argmax(outputs['emotion_logits'], dim=-1)
            intent_preds = torch.argmax(outputs['intent_logits'], dim=-1)

            print(f"\n  预测结果:")
            print(f"    emotion预测: {emotion_preds.tolist()}")
            print(f"    intent预测: {intent_preds.tolist()}")

    except Exception as e:
        print(f"\n❌ 模型前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    print(f"\n{'='*60}")
    print("✓ 所有测试通过！数据读取正常")
    print(f"{'='*60}")

    return True

if __name__ == "__main__":
    success = test_single_batch()
    sys.exit(0 if success else 1)
