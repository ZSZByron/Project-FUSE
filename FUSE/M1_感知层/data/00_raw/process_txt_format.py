"""
处理 SMP2020 TXT 格式数据集
"""

import sys
from pathlib import Path
import pandas as pd

if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

raw_dir = Path(r"H:\AI chat\FUSE\M1_感知层\data\00_raw")
processed_dir = Path(r"H:\AI chat\FUSE\M1_感知层\data\01_labeled")

processed_dir.mkdir(parents=True, exist_ok=True)

# 查找TXT训练文件
import glob
txt_files = glob.glob(str(raw_dir / "**" / "*train*.txt"), recursive=True)

print("[FOUND] TXT training files:")
for f in txt_files:
    print(f"  {Path(f).name}")

# 读取并转换
dfs = []
for txt_file in txt_files:
    try:
        # TXT格式：编号\t文本\t标签
        df = pd.read_csv(txt_file, sep='\t', header=None, names=['数据编号', '文本', '情绪标签'])
        print(f"\n[OK] {Path(txt_file).name}: {len(df)} rows")
        print(f"  Sample: {df.iloc[0]['文本'][:50]}...")
        print(f"  Label: {df.iloc[0]['情绪标签']}")
        dfs.append(df)
    except Exception as e:
        print(f"\n[FAIL] {Path(txt_file).name}: {e}")

if not dfs:
    print("\n[ERROR] No data loaded!")
    sys.exit(1)

# 合并数据
all_data = pd.concat(dfs, axis=0, ignore_index=True)
print(f"\n[OK] Total data: {len(all_data):,} rows")

# 标准化标签
label_mapping = {
    '无情绪': 'neutral',
    '积极': 'happy',
    '愤怒': 'angry',
    '悲伤': 'sad',
    '恐惧': 'fear',
    '惊奇': 'surprise'
}

print("\n[DIST] Original label distribution:")
print(all_data['情绪标签'].value_counts().sort_index())

all_data['情绪标签'] = all_data['情绪标签'].map(label_mapping)
all_data = all_data[all_data['情绪标签'].notna()]

print(f"\n[OK] After standardization: {len(all_data):,} rows")
print("\n[DIST] Standardized distribution:")
print(all_data['情绪标签'].value_counts().sort_index())

# 分层抽样（每类200条）
print("\n[SAMPLE] Layered sampling (200 per class)...")
sampled_dfs = []

for label in all_data['情绪标签'].unique():
    class_df = all_data[all_data['情绪标签'] == label]
    n_samples = min(200, len(class_df))

    if len(class_df) < 200:
        print(f"   [WARN] '{label}' only has {len(class_df)} samples")

    sampled = class_df.sample(n=n_samples, random_state=42)
    sampled_dfs.append(sampled)

sampled_data = pd.concat(sampled_dfs, axis=0).reset_index(drop=True)
print(f"\n[OK] Sampled: {len(sampled_data)} rows")

print("\n[DIST] Final distribution:")
print(sampled_data['情绪标签'].value_counts().sort_index())

# 保存结果
output_file = processed_dir / "smp2020_weibo_emotion_balanced_1200.csv"
sampled_data.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"\n[SAVE] Saved to:")
print(f"   {output_file}")

# 预览
print("\n[PREVIEW] First 5 rows:")
print(sampled_data[['文本', '情绪标签']].head())

print("\n" + "=" * 70)
print("[DONE] Processing complete!")
print("=" * 70)
