import pandas as pd
import random

def validate_and_report(df):
    """Quality statistics check and reporting"""
    print("=" * 80)
    print("质量统计报告 (Quality Statistics Report)")
    print("=" * 80)

    # 1. Column completeness check
    print("\n1. 列完整性检查 (Column Completeness)")
    required_columns = ['数据编号', '文本', '情绪标签', '意图标签']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        print(f"   [X] 缺失列: {missing_columns}")
    else:
        print(f"   [OK] 所有必需列存在: {required_columns}")

    # 2. Row count validation
    print("\n2. 行数验证 (Row Count Validation)")
    expected_rows = 1200
    actual_rows = len(df)
    if actual_rows == expected_rows:
        print(f"   [OK] 行数正确: {actual_rows}")
    else:
        print(f"   [X] 行数不匹配: 期望 {expected_rows}, 实际 {actual_rows}")

    # 3. Null value check
    print("\n3. 空值检查 (Null Value Check)")
    null_counts = df.isnull().sum()
    if null_counts.sum() == 0:
        print(f"   [OK] 无空值")
    else:
        print(f"   [X] 发现空值:")
        for col, count in null_counts.items():
            if count > 0:
                print(f"      {col}: {count} 个空值")

    # 4. Distribution statistics
    print("\n4. 标签分布统计 (Label Distribution)")
    label_counts = df['意图标签'].value_counts()
    for label, count in label_counts.items():
        percentage = (count / len(df)) * 100
        print(f"   {label}: {count} ({percentage:.1f}%)")

    # 5. Anomaly detection
    print("\n5. 异常检测 (Anomaly Detection)")
    max_percentage = (label_counts.max() / len(df)) * 100
    if max_percentage > 50:
        print(f"   [WARN] 警告: 单个标签占比超过50% ({max_percentage:.1f}%) - 可能存在Prompt偏差")
    else:
        print(f"   [OK] 标签分布合理 (最大占比 {max_percentage:.1f}%)")

    unclassifiable_count = label_counts.get('表达-无法分类', 0)
    unclassifiable_percentage = (unclassifiable_count / len(df)) * 100
    if unclassifiable_percentage > 5:
        print(f"   [WARN] 警告: '表达-无法分类'占比过高 ({unclassifiable_percentage:.1f}%)")
    else:
        print(f"   [OK] '表达-无法分类'占比正常 ({unclassifiable_percentage:.1f}%)")

    # 6. Random sampling display
    print("\n6. 随机样本展示 (Random Sample Display)")
    random.seed(42)
    sample_size = min(30, len(df))
    sample_indices = random.sample(range(len(df)), sample_size)

    for i, idx in enumerate(sample_indices, 1):
        text = df.iloc[idx]['文本']
        label = df.iloc[idx]['意图标签']
        text_preview = text[:50] + "..." if len(text) > 50 else text
        print(f"   {i}. {text_preview} -> {label}")

    print("\n" + "=" * 80)
    print("验证完成 (Validation Complete)")
    print("=" * 80)

# Load data
print("正在加载数据...")
df = pd.read_csv('FUSE/M1_感知层/data/01_labeled/smp2020_weibo_emotion_intent_1200.csv', encoding='utf-8-sig')

# Run validation
validate_and_report(df)
