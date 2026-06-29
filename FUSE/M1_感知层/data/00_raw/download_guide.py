"""
SMP2020 数据集下载和处理指南（完全手动版）

由于百度盘需要浏览器验证，必须手动下载
"""

import os
import sys
from pathlib import Path

# 设置控制台编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

print("=" * 70)
print("SMP2020-EWECT Weibo Emotion Dataset - Download Guide")
print("=" * 70)

print("\n[METHOD] Official Baidu Drive (Recommended)")
print("-" * 70)

print("\n1. VISIT the link:")
print("   https://pan.baidu.com/s/1JeKK1dNlKFzbk_TXuOdCVw")

print("\n2. ENTER extraction code:")
print("   isp0")

print("\n3. DOWNLOAD the files:")
print("   - usual_train.xlsx (通用微博训练集)")
print("   - virus_train.xlsx (疫情微博训练集)")
print("   - usual_test.xlsx (通用微博测试集, optional)")
print("   - virus_test.xlsx (疫情微博测试集, optional)")

print("\n4. UNZIP with password:")
print("   smp2020ewect")

print("\n5. PLACE files in:")
print("   H:\\AI chat\\FUSE\\M1_感知层\\data\\00_raw\\")

print("\n" + "=" * 70)
print("After downloading, run:")
print("   python H:\\AI chat\\FUSE\\data\\auto_download_process.py")
print("=" * 70)

print("\n[INFO] What the script will do:")
print("   1. Convert XLSX to CSV")
print("   2. Merge usual + virus data")
print("   3. Standardize labels (neutral, happy, angry, sad, fear, surprise)")
print("   4. Layered sampling: 200 per class (1200 total)")
print("   5. Save to: H:\\AI chat\\FUSE\\M1_感知层\\data\\01_labeled\\smp2020_weibo_emotion_balanced_1200.csv")

print("\n[FORMAT] Expected data columns:")
print("   - 数据编号 (ID)")
print("   - 文本 (Weibo text)")
print("   - 情绪标签 (Emotion: 无情绪/积极/愤怒/悲伤/恐惧/惊奇)")

print("\n" + "=" * 70)

# 检查当前文件
DATA_DIR = Path(__file__).parent / "raw"
existing_files = list(DATA_DIR.glob("*.xlsx")) + list(DATA_DIR.glob("*train*.csv"))

if existing_files:
    print(f"\n[FOUND] {len(existing_files)} potential data file(s):")
    for f in existing_files:
        print(f"   - {f.name}")
    print("\n[READY] You can now run the processing script!")
else:
    print("\n[WAITING] Please download the data first.")

print("\n" + "=" * 70)
