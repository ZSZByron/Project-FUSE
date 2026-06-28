"""
SMP2020-EWECT 微博情绪数据集下载与分层抽样脚本

数据集来源：
- AI Studio（推荐）: PaddleNLP项目中的CSV版本
- 通用微博(usual): 27,768训练 + 2,000验证 + 5,000测试
- 疫情微博(virus): 8,606训练 + 2,000验证 + 3,000测试

情绪标签（6类）：
- neutral（无情绪）
- happy（积极）
- angry（愤怒）
- sad（悲伤）
- fear（恐惧）
- surprise（惊奇）

目标：按类别分层抽取，每类200条，共1200条平衡数据集
"""

import os
import sys
import zipfile
import requests
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置区 ====================
# 数据目录（相对于脚本位置）
DATA_DIR = Path(__file__).parent / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "processed"

# AI Studio 数据集 URL（需要手动下载，或使用直接链接）
# 如果你有 AI Studio 账号，可以直接从项目页面下载
# 项目：PaddleNLP实战:微博舆情分析Web系统
# 数据集：SMP微博情绪6分类数据集

# ==================== 工具函数 ====================
def download_file(url, dest_path, desc="下载中"):
    """带进度条的文件下载"""
    response = requests.get(url, stream=True)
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

def layered_sampling(df, label_col='情绪标签', n_per_class=200, random_state=42):
    """
    按类别分层抽样

    Args:
        df: 原始数据DataFrame
        label_col: 标签列名
        n_per_class: 每类抽取数量
        random_state: 随机种子

    Returns:
        抽样后的DataFrame
    """
    sampled_dfs = []

    for label in df[label_col].unique():
        class_df = df[df[label_col] == label]
        n_samples = min(n_per_class, len(class_df))

        if len(class_df) < n_per_class:
            print(f"⚠️  警告: 类别 '{label}' 只有 {len(class_df)} 条数据，少于 {n_per_class} 条")

        sampled = class_df.sample(n=n_samples, random_state=random_state)
        sampled_dfs.append(sampled)

    result = pd.concat(sampled_dfs, axis=0).reset_index(drop=True)
    return result

# ==================== 主流程 ====================
def main():
    """主函数：下载 -> 合并 -> 分层抽样 -> 保存"""

    # 设置控制台编码为 UTF-8
    if sys.platform == 'win32':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

    print("=" * 60)
    print("SMP2020-EWECT Weibo Emotion Dataset Processing")
    print("=" * 60)

    # 1. 创建目录
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # 2. 下载或加载数据
    # 注意：由于 AI Studio 需要登录，建议手动下载或使用已有文件

    csv_files = [
        "usual_train.csv",
        "virus_train.csv",
        "usual_eval_labeled.csv",
        "virus_eval_labeled.csv"
    ]

    existing_files = [f for f in csv_files if (DATA_DIR / f).exists()]

    if not existing_files:
        print("\n[ERROR] No data files found!")
        print("\nPlease manually download SMP2020 Weibo Emotion Dataset from:")
        print("1. AI Studio (Recommended):")
        print("   - Project: PaddleNLP Weibo Sentiment Analysis")
        print("   - Dataset: SMP Weibo Emotion 6-Class Dataset")
        print("   - Files: usual_train.csv, virus_train.csv, etc.")
        print("\n2. Official Baidu Drive (includes xlsx + txt)")
        print("\n3. Place downloaded CSV files in:")
        print(f"   {DATA_DIR}")
        return

    print(f"\n[OK] Found {len(existing_files)} data files")

    # 3. Load and merge data
    print("\n[LOADING] Loading data...")
    dfs = []

    for file in existing_files:
        file_path = DATA_DIR / file
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
            print(f"   [OK] {file}: {len(df)} rows")
            dfs.append(df)
        except Exception as e:
            print(f"   [FAIL] {file}: Failed to read - {e}")

    if not dfs:
        print("\n[ERROR] No data files were successfully loaded!")
        return

    # Merge all data
    all_data = pd.concat(dfs, axis=0, ignore_index=True)
    print(f"\n[OK] Total data: {len(all_data):,} rows")

    # 4. Check data structure
    print("\n[COLUMNS] Data columns:")
    print(all_data.columns.tolist())

    print("\n[DIST] Original class distribution:")
    label_col = None
    possible_cols = ['情绪标签', 'label', '标签', '情感', 'emotion']

    for col in possible_cols:
        if col in all_data.columns:
            label_col = col
            break

    if label_col is None:
        print("\n[ERROR] Emotion label column not found!")
        print(f"   Available columns: {all_data.columns.tolist()}")
        return

    print(all_data[label_col].value_counts().sort_index())

    # 5. Standardize labels (if needed)
    # Unify to English labels: neutral, happy, angry, sad, fear, surprise
    label_mapping = {
        '无情绪': 'neutral',
        '积极': 'happy',
        '愤怒': 'angry',
        '悲伤': 'sad',
        '恐惧': 'fear',
        '惊奇': 'surprise',
        # Other possible mappings
        'neutral': 'neutral',
        'happy': 'happy',
        'angry': 'angry',
        'sad': 'sad',
        'fear': 'fear',
        'surprise': 'surprise'
    }

    all_data[label_col] = all_data[label_col].map(label_mapping)

    # Remove unmapped samples
    all_data = all_data[all_data[label_col].notna()]
    print(f"\n[OK] Data after standardization: {len(all_data):,} rows")

    # 6. Layered sampling (200 per class)
    print("\n[SAMPLE] Starting layered sampling (200 per class)...")
    sampled_data = layered_sampling(
        all_data,
        label_col=label_col,
        n_per_class=200,
        random_state=42
    )

    print(f"\n[OK] Sampling complete: {len(sampled_data)} rows")

    print("\n[DIST] Sampled class distribution:")
    print(sampled_data[label_col].value_counts().sort_index())

    # 7. Save results
    output_file = PROCESSED_DIR / "smp2020_weibo_emotion_balanced_1200.csv"
    sampled_data.to_csv(output_file, index=False, encoding='utf-8-sig')

    print(f"\n[SAVE] Data saved to:")
    print(f"   {output_file}")

    # 8. Preview data
    print("\n[PREVIEW] Data preview (first 5 rows):")
    print(sampled_data[['文本', label_col]].head() if '文本' in sampled_data.columns else sampled_data.head())

    print("\n" + "=" * 60)
    print("[DONE] Processing complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
