"""
测试运行脚本 - 使用test_数据集验证整套程序
"""

import sys
import os
from pathlib import Path

# 添加FUSE目录到Python路径
fuse_dir = Path(__file__).parent
sys.path.insert(0, str(fuse_dir))

from configs.test_config import TestTrainingConfig
from train import Trainer

def main():
    """主测试函数"""
    print("=" * 60)
    print("FUSE Test Run - Using test_ Dataset")
    print("=" * 60)
    print()
    
    # 加载测试配置
    config = TestTrainingConfig()
    
    print("Test Configuration:")
    print(f"  Model: {config.model_name}")
    print(f"  Data: {config.train_file}")
    print(f"  Epochs: {config.num_epochs}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  Device: {config.device}")
    print()
    
    # 检查数据文件
    data_path = config.data_dir / config.train_file
    if not data_path.exists():
        print(f"ERROR: Data file not found: {data_path}")
        return False
    
    print(f"Data file: {data_path}")
    print(f"File size: {data_path.stat().st_size} bytes")
    print()
    
    try:
        # 创建训练器
        print("Creating trainer...")
        trainer = Trainer(config)
        
        # 开始训练
        print("Starting test training...")
        print("=" * 60)
        trainer.train()
        
        print("=" * 60)
        print("Test run completed successfully!")
        print()
        print("Check results:")
        print(f"  Logs: {config.log_dir}")
        print(f"  Checkpoints: {config.output_dir}")
        print(f"  TensorBoard: {config.tensorboard_dir}")
        
        return True
        
    except Exception as e:
        print("=" * 60)
        print(f"ERROR: Test run failed!")
        print(f"Exception: {type(e).__name__}")
        print(f"Message: {str(e)}")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)