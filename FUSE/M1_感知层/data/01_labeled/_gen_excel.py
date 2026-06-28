import csv
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

src = r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\all_labeled_balanced.csv'
out = r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\all_labeled_balanced_editable.xlsx'

# Read data
rows = []
with open(src, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    fieldnames = [fn.lstrip('\ufeff') for fn in reader.fieldnames]
    for row in reader:
        clean = {}
        for fn, v in row.items():
            key = fn.lstrip('\ufeff') if fn.startswith('\ufeff') else fn
            clean[key] = v
        rows.append(clean)

# Labels
emotions = ['happy', 'angry', 'neutral', 'surprise', 'fear', 'sad']
coarse_emotions = ['正面', '中性', '负面']
fine_intents = [
    '观点-指责', '观点-抱怨', '观点-批评', '投诉', '表达-吐槽',
    '资讯-分享', '资讯-提问', '咨询', '资讯-求证', '资讯-推测',
    '建议', '建议-建议', '建议-呼吁', '观点-赞扬', '表扬', '其它'
]
coarse_intents = ['投诉', '咨询', '建议', '表扬', '其它']

wb = Workbook()

# --- Sheet 1: Labels Reference ---
ws_labels = wb.active
ws_labels.title = '标签参考'

header_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
header_font = Font(color='FFFFFF', bold=True)
thin_border = Border(
    left=Side(style='thin'), right=Side(style='thin'),
    top=Side(style='thin'), bottom=Side(style='thin')
)

# Emotion mapping table
ws_labels['A1'] = 'emotion'
ws_labels['B1'] = 'emotion_id'
ws_labels['C1'] = 'coarse_emotion'
for cell in [ws_labels['A1'], ws_labels['B1'], ws_labels['C1']]:
    cell.fill = header_fill
    cell.font = header_font
    cell.border = thin_border

emotion_table = [
    ('happy', '2', '正面'), ('happy', '2', '负面'),
    ('angry', '0', '正面'), ('angry', '0', '负面'),
    ('neutral', '3', '中性'),
    ('surprise', '5', '中性'),
    ('fear', '1', '中性'), ('fear', '1', '负面'),
    ('sad', '4', '负面'),
]
for i, (e, eid, ce) in enumerate(emotion_table, 2):
    ws_labels.cell(row=i, column=1, value=e).border = thin_border
    ws_labels.cell(row=i, column=2, value=eid).border = thin_border
    ws_labels.cell(row=i, column=3, value=ce).border = thin_border

# Intent mapping table
ws_labels['E1'] = 'fine_intent'
ws_labels['F1'] = 'coarse_intent'
ws_labels['G1'] = 'intent_id'
for cell in [ws_labels['E1'], ws_labels['F1'], ws_labels['G1']]:
    cell.fill = header_fill
    cell.font = header_font
    cell.border = thin_border

intent_table = [
    ('观点-指责', '投诉', '0'), ('观点-抱怨', '投诉', '0'), ('观点-批评', '投诉', '0'),
    ('投诉', '投诉', '0'), ('表达-吐槽', '投诉', '0'),
    ('资讯-分享', '咨询', '1'), ('资讯-提问', '咨询', '1'), ('咨询', '咨询', '1'),
    ('资讯-求证', '咨询', '1'), ('资讯-推测', '咨询', '1'),
    ('建议', '建议', '2'), ('建议-建议', '建议', '2'), ('建议-呼吁', '建议', '2'),
    ('观点-赞扬', '表扬', '3'), ('表扬', '表扬', '3'),
    ('其它', '其它', '-100'),
]
for i, (fi, ci, iid) in enumerate(intent_table, 2):
    ws_labels.cell(row=i, column=5, value=fi).border = thin_border
    ws_labels.cell(row=i, column=6, value=ci).border = thin_border
    ws_labels.cell(row=i, column=7, value=iid).border = thin_border

ws_labels.column_dimensions['A'].width = 14
ws_labels.column_dimensions['B'].width = 12
ws_labels.column_dimensions['C'].width = 16
ws_labels.column_dimensions['E'].width = 16
ws_labels.column_dimensions['F'].width = 16
ws_labels.column_dimensions['G'].width = 12

# --- Hidden sheet: dropdown source lists ---
ws_lists = wb.create_sheet('_lists')
for i, v in enumerate(emotions, 1):
    ws_lists.cell(row=i, column=1, value=v)
for i, v in enumerate(coarse_emotions, 1):
    ws_lists.cell(row=i, column=2, value=v)
for i, v in enumerate(fine_intents, 1):
    ws_lists.cell(row=i, column=3, value=v)
for i, v in enumerate(coarse_intents, 1):
    ws_lists.cell(row=i, column=4, value=v)
ws_lists.sheet_state = 'hidden'

# --- Sheet 2: Data with dropdowns ---
ws_data = wb.create_sheet('数据')

cols = ['text', 'emotion', 'emotion_id', 'coarse_emotion', 'fine_intent', 'intent_id', 'coarse_intent', 'state_id', 'source', 'confidence']

# Header
for j, col in enumerate(cols, 1):
    cell = ws_data.cell(row=1, column=j, value=col)
    cell.fill = header_fill
    cell.font = header_font
    cell.border = thin_border
    cell.alignment = Alignment(horizontal='center')

# Data rows
orange_fill = PatternFill(start_color='FFC000', end_color='FFC000', fill_type='solid')
yellow_fill = PatternFill(start_color='FFFF00', end_color='FFFF00', fill_type='solid')

for i, row in enumerate(rows, 2):
    is_missing = (row.get('emotion_id') == '0' and row.get('intent_id') == '0' and row.get('state_id') == '0')
    for j, col in enumerate(cols, 1):
        val = row.get(col, '')
        cell = ws_data.cell(row=i, column=j, value=val)
        cell.border = thin_border
        if is_missing:
            if col in ('emotion', 'coarse_emotion', 'fine_intent', 'coarse_intent'):
                cell.fill = orange_fill
            elif col in ('emotion_id', 'intent_id', 'state_id'):
                cell.fill = yellow_fill

last_row = len(rows) + 1

# Data validations with dropdown lists
dv_emotion = DataValidation(
    type='list',
    formula1='_lists!$A$1:$A$6',
    allow_blank=False
)
dv_emotion.error = '请从列表中选择'
dv_emotion.errorTitle = '无效输入'
ws_data.add_data_validation(dv_emotion)
dv_emotion.add(f'B2:B{last_row}')

dv_coarse_emotion = DataValidation(
    type='list',
    formula1='_lists!$B$1:$B$3',
    allow_blank=False
)
ws_data.add_data_validation(dv_coarse_emotion)
dv_coarse_emotion.add(f'D2:D{last_row}')

dv_fine_intent = DataValidation(
    type='list',
    formula1='_lists!$C$1:$C$16',
    allow_blank=False
)
ws_data.add_data_validation(dv_fine_intent)
dv_fine_intent.add(f'E2:E{last_row}')

dv_coarse_intent = DataValidation(
    type='list',
    formula1='_lists!$D$1:$D$5',
    allow_blank=False
)
ws_data.add_data_validation(dv_coarse_intent)
dv_coarse_intent.add(f'G2:G{last_row}')

# Column widths
ws_data.column_dimensions['A'].width = 60
ws_data.column_dimensions['B'].width = 12
ws_data.column_dimensions['C'].width = 12
ws_data.column_dimensions['D'].width = 14
ws_data.column_dimensions['E'].width = 14
ws_data.column_dimensions['F'].width = 12
ws_data.column_dimensions['G'].width = 14
ws_data.column_dimensions['H'].width = 10
ws_data.column_dimensions['I'].width = 18
ws_data.column_dimensions['J'].width = 12

# Freeze header
ws_data.freeze_panes = 'A2'

wb.save(out)
print(f'Excel saved: {out}')
print(f'Total rows: {len(rows)}')
