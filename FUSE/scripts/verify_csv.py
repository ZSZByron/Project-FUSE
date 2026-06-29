import pandas as pd
import os

# Get the correct path relative to script location
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(script_dir, '../data/processed/smp2020_weibo_emotion_intent_1200.csv')

# Load the CSV
df = pd.read_csv(csv_path, encoding='utf-8-sig')

# Basic stats
print(f'Total rows: {len(df)}')
print(f'Columns: {list(df.columns)}')
print(f'\nNull values:\n{df.isnull().sum()}')

# Check intent labels
print(f'\nIntent label value counts:')
print(df['意图标签'].value_counts())

# Verify all labels are valid
valid_labels = {
    '资讯-提问', '资讯-求证', '资讯-推测', '资讯-分享',
    '观点-赞扬', '观点-批评', '观点-指责', '观点-抱怨',
    '建议-建议', '建议-呼吁', '表达-吐槽', '表达-调侃', '表达-无法分类'
}

unique_labels = set(df['意图标签'].unique())
invalid_labels = unique_labels - valid_labels

print(f'\nInvalid labels found: {len(invalid_labels)}')
if invalid_labels:
    print(f'Invalid labels: {invalid_labels}')
else:
    print('All labels are valid!')
