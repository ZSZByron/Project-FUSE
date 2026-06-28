"""
AI Studio 数据集自动下载脚本

使用 paddle.dataset 或 aistudio SDK 自动下载
"""

import os
from pathlib import Path

# 尝试使用 AI Studio SDK 下载
try:
    from aistudio import dataset

    print("正在连接 AI Studio...")

    # 下载 PaddleNLP 项目中的数据集
    # 需要先配置 AI Studio token
    data_path = dataset.get(
        "SMP微博情绪6分类数据集",
        save_dir=Path(__file__).parent / "raw"
    )

    print(f"数据已下载至: {data_path}")

except ImportError:
    print("未安装 AI Studio SDK，请手动下载:")
    print("1. pip install aistudio")
    print("2. 配置 AI Studio token")
    print("3. 或参考 README.md 手动下载")
except Exception as e:
    print(f"自动下载失败: {e}")
    print("\n请手动下载，参考 README.md")
