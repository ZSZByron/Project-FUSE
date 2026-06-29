"""Train baseline model on original 951-sample dataset.
Saves to checkpoints/best_model_baseline/.
"""
import os
from dotenv import load_dotenv
load_dotenv()
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import sys
import shutil
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from train import Trainer
from configs.training_config import TrainingConfig

# Override config for baseline training
config = TrainingConfig()
config.train_file = "train.jsonl"  # Original 951 samples
config.output_dir = Path(r"H:\AI chat\FUSE\M1_感知层\models")

print("=" * 50)
print("BASELINE TRAINING (original 951 samples)")
print("=" * 50)
print(f"Train file: {config.train_file}")
print(f"Device: {config.device}")

trainer = Trainer(config)
trainer.train()

# Rename best_model_augmented -> best_model_baseline
src = config.output_dir / "best_model_augmented"
dst = config.output_dir / "best_model_baseline"
if src.exists():
    if dst.exists():
        shutil.rmtree(dst)
    shutil.move(str(src), str(dst))
    print(f"Renamed {src} -> {dst}")
else:
    print(f"WARNING: {src} not found!")

print("\nBaseline training completed.")
