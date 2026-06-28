import pandas as pd

# Load the CSV
df = pd.read_csv('FUSE/M1_感知层/data/01_labeled/smp2020_weibo_emotion_intent_1200.csv', encoding='utf-8-sig')

# Show first 5 rows with proper column names
print('First 5 rows:')
print(df.head())

# Check if all labels are the default fallback
print(f'\nUnique intent labels: {df["意图标签"].unique()}')
print(f'Label distribution:')
print(df['意图标签'].value_counts())
