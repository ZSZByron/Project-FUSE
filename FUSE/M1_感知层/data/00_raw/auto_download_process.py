"""
SMP2020 数据集自动下载、解压、处理脚本
自动从百度盘下载、解压、转换为CSV、分层抽样
"""

import os
import sys
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# 设置控制台编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ==================== 配置区 ====================
DATA_DIR = Path(__file__).parent / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "processed"

# 百度盘信息
BAIDU_URL = "https://pan.baidu.com/s/1JeKK1dNlKFzbk_TXuOdCVw"
BAIDU_CODE = "isp0"
UNZIP_PASSWORD = "smp2020ewect"

# ==================== 工具函数 ====================
def download_file(url, dest_path, desc="Downloading"):
    """带进度条的文件下载"""
    try:
        response = requests.get(url, stream=True, timeout=60)
        total = int(response.headers.get('content-length', 0))

        with open(dest_path, 'wb') as f, tqdm(
            desc=desc,
            total=total,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for data in response.iter_content(chunk_size=1024):
                size = f.write(data)
                bar.update(size)
        return True
    except Exception as e:
        print(f"Download failed: {e}")
        return False

def extract_with_password(zip_path, extract_to, password):
    """解压带密码的压缩包"""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_to, pwd=password.encode('utf-8'))
        return True
    except Exception as e:
        print(f"Extraction failed: {e}")
        return False

def xlsx_to_csv(xlsx_path, csv_path):
    """将 XLSX 转换为 CSV"""
    try:
        df = pd.read_excel(xlsx_path, engine='openpyxl')
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')
        return True
    except Exception as e:
        print(f"Conversion failed: {e}")
        return False

def layered_sampling(df, label_col='情绪标签', n_per_class=200, random_state=42):
    """按类别分层抽样"""
    sampled_dfs = []

    for label in df[label_col].unique():
        class_df = df[df[label_col] == label]
        n_samples = min(n_per_class, len(class_df))

        if len(class_df) < n_per_class:
            print(f"   [WARN] Class '{label}' only has {len(class_df)} samples (< {n_per_class})")

        sampled = class_df.sample(n=n_samples, random_state=random_state)
        sampled_dfs.append(sampled)

    return pd.concat(sampled_dfs, axis=0).reset_index(drop=True)

# ==================== 主流程 ====================
def main():
    print("=" * 70)
    print("SMP2020-EWECT Weibo Emotion Dataset: Auto Download & Process")
    print("=" * 70)

    # 创建目录
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # ==================== 步骤1: 尝试自动下载 ====================
    print("\n[STEP 1] Attempting auto-download from Baidu Drive...")

    # 注意：百度盘需要浏览器验证，纯 Python 难以实现
    print("   [INFO] Baidu Drive requires browser verification.")
    print("   [INFO] Auto-download not available. Please download manually:")
    print(f"   - URL: {BAIDU_URL}")
    print(f"   - Code: {BAIDU_CODE}")
    print(f"   - Unzip Password: {UNZIP_PASSWORD}")

    # ==================== 步骤2: 检查已下载文件 ====================
    print("\n[STEP 2] Checking for downloaded files...")

    # 查找可能的文件
    possible_files = list(DATA_DIR.glob("*.xlsx")) + list(DATA_DIR.glob("*.zip")) + list(DATA_DIR.glob("*.csv"))

    if not possible_files:
        print("\n[ERROR] No data files found in:", DATA_DIR)
        print("\nPlease download and extract the dataset first:")
        print("1. Visit:", BAIDU_URL)
        print("2. Enter code:", BAIDU_CODE)
        print("3. Unzip with password:", UNZIP_PASSWORD)
        print("4. Place all .xlsx or .csv files in:", DATA_DIR)
        return

    print(f"\n[OK] Found {len(possible_files)} file(s):")
    for f in possible_files:
        print(f"   - {f.name}")

    # ==================== 步骤3: 转换 XLSX 为 CSV ====================
    print("\n[STEP 3] Converting XLSX to CSV (if needed)...")

    csv_files = []

    for xlsx_file in DATA_DIR.glob("*.xlsx"):
        csv_file = DATA_DIR / f"{xlsx_file.stem}.csv"
        print(f"   Converting: {xlsx_file.name} -> {csv_file.name}")

        if xlsx_to_csv(xlsx_file, csv_file):
            csv_files.append(csv_file)
            print(f"   [OK] {csv_file.name}")
        else:
            print(f"   [FAIL] {xlsx_file.name}")

    # 添加已有的 CSV 文件
    existing_csv = list(DATA_DIR.glob("*.csv"))
    csv_files.extend(existing_csv)

    if not csv_files:
        print("\n[ERROR] No CSV files available!")
        return

    print(f"\n[OK] Total CSV files: {len(csv_files)}")

    # ==================== 步骤4: 加载并合并数据 ====================
    print("\n[STEP 4] Loading and merging data...")

    dfs = []
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file, encoding='utf-8')
            print(f"   [OK] {csv_file.name}: {len(df)} rows")
            dfs.append(df)
        except Exception as e:
            print(f"   [FAIL] {csv_file.name}: {e}")

    if not dfs:
        print("\n[ERROR] Failed to load any data!")
        return

    all_data = pd.concat(dfs, axis=0, ignore_index=True)
    print(f"\n[OK] Total data: {len(all_data):,} rows")

    # ==================== 步骤5: 标准化标签 ====================
    print("\n[STEP 5] Standardizing labels...")

    # 查找标签列
    label_col = None
    possible_cols = ['情绪标签', 'label', '标签', '情感', 'emotion']

    for col in possible_cols:
        if col in all_data.columns:
            label_col = col
            break

    if label_col is None:
        print("\n[ERROR] Label column not found!")
        print("   Available columns:", all_data.columns.tolist())
        return

    print(f"   Label column: {label_col}")
    print("\n   Original distribution:")
    print(all_data[label_col].value_counts().sort_index())

    # 标签映射
    label_mapping = {
        '无情绪': 'neutral', '无情绪（neutral）': 'neutral', 'neural': 'neutral',
        '积极': 'happy', '积极（happy）': 'happy',
        '愤怒': 'angry', '愤怒（angry）': 'angry',
        '悲伤': 'sad', '悲伤（sad）': 'sad',
        '恐惧': 'fear', '恐惧（fear）': 'fear',
        '惊奇': 'surprise', '惊奇（surprise）': 'surprise',
        # English
        'neutral': 'neutral', 'happy': 'happy', 'angry': 'angry',
        'sad': 'sad', 'fear': 'fear', 'surprise': 'surprise'
    }

    all_data[label_col] = all_data[label_col].str.strip().map(label_mapping)
    all_data = all_data[all_data[label_col].notna()]

    print(f"\n[OK] Standardized data: {len(all_data):,} rows")

    # ==================== 步骤6: 分层抽样 ====================
    print("\n[STEP 6] Layered sampling (200 per class)...")

    sampled_data = layered_sampling(
        all_data,
        label_col=label_col,
        n_per_class=200,
        random_state=42
    )

    print(f"\n[OK] Sampled data: {len(sampled_data)} rows")
    print("\n   Final distribution:")
    print(sampled_data[label_col].value_counts().sort_index())

    # ==================== 步骤7: 保存结果 ====================
    print("\n[STEP 7] Saving results...")

    output_file = PROCESSED_DIR / "smp2020_weibo_emotion_balanced_1200.csv"
    sampled_data.to_csv(output_file, index=False, encoding='utf-8-sig')

    print(f"\n[SAVE] Balanced dataset saved to:")
    print(f"   {output_file}")

    # 预览
    print("\n[PREVIEW] First 5 rows:")
    text_col = '文本' if '文本' in sampled_data.columns else sampled_data.columns[1]
    print(sampled_data[[text_col, label_col]].head())

    print("\n" + "=" * 70)
    print("[DONE] Processing complete!")
    print("=" * 70)

if __name__ == "__main__":
    main()
