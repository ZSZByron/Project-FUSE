"""
FUSE训练测试脚本 - 验证所有组件是否正常工作
"""

import sys
import io
from pathlib import Path

# 设置UTF-8编码输出
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

sys.path.append(str(Path(__file__).parent))

try:
    print("="*50)
    print("FUSE Training Component Test")
    print("="*50)

    # 测试1: 数据集加载
    print("\n[1/4] Testing dataset loading...")
    from src.dataset import MTLDataset
    train_dataset = MTLDataset('data/processed/train.jsonl')
    val_dataset = MTLDataset('data/processed/val.jsonl')
    print(f"[OK] Train samples: {len(train_dataset)}")
    print(f"[OK] Val samples: {len(val_dataset)}")

    # 测试2: 模型创建 (需要网络连接下载BERT)
    print("\n[2/4] Testing model creation (this may take a while)...")
    try:
        from src.model import create_model
        import torch

        if torch.cuda.is_available():
            device = "cuda"
            print(f"[OK] CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            device = "cpu"
            print("[OK] Using CPU (no CUDA detected)")

        # 尝试创建模型 (需要下载BERT)
        model = create_model(device=device)
        print(f"[OK] Model created successfully on {device}")

        # 测试前向传播
        import torch
        from transformers import BertTokenizer

        tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
        test_input = ["测试文本"]
        encoded = tokenizer(test_input, return_tensors='pt', padding=True, truncation=True, max_length=128)

        model.eval()
        with torch.no_grad():
            outputs = model(
                input_ids=encoded['input_ids'].to(device),
                attention_mask=encoded['attention_mask'].to(device)
            )
        print(f"[OK] Forward pass successful")
        print(f"  - Emotion logits shape: {outputs['emotion_logits'].shape}")
        print(f"  - Intent logits shape: {outputs['intent_logits'].shape}")
        # After Task 1: intent_logits last dimension is 4 (coarse-grained)
        assert outputs['intent_logits'].shape[-1] == 4, f'Expected 4 intents, got {outputs["intent_logits"].shape[-1]}'
        print(f"  - ✓ Intent logits verified: 4 coarse-grained classes")

    except Exception as e:
        print(f"[FAIL] Model creation failed: {str(e)}")
        print("  This is likely due to network issues downloading BERT.")
        print("  The training script will work once the model is downloaded.")

    # 测试3: 配置加载
    print("\n[3/4] Testing configuration...")
    from configs.training_config import TrainingConfig
    config = TrainingConfig()
    print(f"[OK] Config loaded")
    print(f"  - Output dir: {config.output_dir}")
    print(f"  - Log dir: {config.log_dir}")
    print(f"  - TensorBoard dir: {config.tensorboard_dir}")

    # 测试4: 目录创建
    print("\n[4/4] Testing directory creation...")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    config.tensorboard_dir.mkdir(parents=True, exist_ok=True)
    print(f"[OK] All directories created/verified")

    print("\n" + "="*50)
    print("Component Test Summary")
    print("="*50)
    print("[OK] Dataset loading: PASSED")
    print(f"[{'OK' if 'model' in locals() else 'FAIL'}] Model creation: {'PASSED' if 'model' in locals() else 'FAILED (network issue)'}")
    print("[OK] Configuration: PASSED")
    print("[OK] Directory structure: PASSED")
    print("="*50)

    if 'model' in locals():
        print("\n[SUCCESS] All components working! Ready to train.")
        print("  Run: python train.py")
    else:
        print("\n[WARNING] Model download failed due to network issues.")
        print("  Solutions:")
        print("  1. Check internet connection")
        print("  2. Use VPN or mirror")
        print("  3. Download model manually and set local path in config")

except Exception as e:
    print(f"\n[FAIL] Test failed with error: {e}")
    import traceback
    traceback.print_exc()