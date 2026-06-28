import csv
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side, numbers
from openpyxl.utils import get_column_letter

src = r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\all_labeled_balanced.csv'
out = r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\all_labeled_balanced_v3.xlsx'

# === Canonical Mapping ===
emotion2id = {'angry': 0, 'fear': 1, 'happy': 2, 'neutral': 3, 'sad': 4, 'surprise': 5}
fine2coarse_emotion = {'happy': '正面', 'angry': '负面', 'fear': '负面', 'sad': '负面', 'neutral': '中性', 'surprise': '中性'}
coarse_emotion2id = {'正面': 0, '中性': 1, '负面': 2}
fine2coarse_intent = {
    '观点-指责': '投诉', '观点-批评': '投诉', '观点-抱怨': '投诉', '观点-赞扬': '表扬',
    '建议-建议': '建议', '建议-呼吁': '建议', '资讯-分享': '咨询', '资讯-推测': '咨询',
    '资讯-求证': '咨询', '资讯-提问': '咨询', '表达-抒发': '其它', '表达-吐槽': '投诉',
    '表达-调侃': '其它', '投诉': '投诉', '咨询': '咨询', '建议': '建议', '表扬': '表扬', '其它': '其它'
}
fine2intent_id = {
    '观点-指责': 0, '观点-批评': 0, '观点-抱怨': 0, '观点-赞扬': 3,
    '建议-建议': 2, '建议-呼吁': 2, '资讯-分享': 1, '资讯-推测': 1,
    '资讯-求证': 1, '资讯-提问': 1, '表达-抒发': -100, '表达-吐槽': 0, '表达-调侃': -100,
    '投诉': 0, '咨询': 1, '建议': 2, '表扬': 3, '其它': -100
}
coarse_intent2id = {'投诉': 0, '咨询': 1, '建议': 2, '表扬': 3, '其它': 4}
state_matrix = {
    '投诉,正面': 0, '投诉,中性': 1, '投诉,负面': 2,
    '咨询,正面': 3, '咨询,中性': 4, '咨询,负面': 5,
    '建议,正面': 6, '建议,中性': 7, '建议,负面': 8,
    '表扬,正面': 9, '表扬,中性': 10, '表扬,负面': 11,
    '其它,正面': 12, '其它,中性': 13, '其它,负面': 14
}

# All fine_intents: canonical sub-classes + bare ones (all valid for dropdown)
all_fine_intents = sorted(list(set(list(fine2coarse_intent.keys()))))

# === Read & Auto-fix ===
rows = []
with open(src, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    fieldnames = [fn.lstrip('\ufeff') for fn in reader.fieldnames]
    for row_raw in reader:
        row = {}
        for fn, v in row_raw.items():
            key = fn.lstrip('\ufeff') if fn.startswith('\ufeff') else fn
            row[key] = v
        rows.append(row)

# === Excel ===
wb = Workbook()

# --- Sheet: _mapping (hidden, for VLOOKUP) ---
ws_map = wb.create_sheet('_mapping')
# Emotion -> coarse_emotion mapping
ws_map['A1'] = 'emotion'
ws_map['B1'] = 'coarse_emotion'
for i, (e, ce) in enumerate(sorted(fine2coarse_emotion.items()), 2):
    ws_map.cell(row=i, column=1, value=e)
    ws_map.cell(row=i, column=2, value=ce)

# Emotion -> emotion_id
ws_map['D1'] = 'emotion'
ws_map['E1'] = 'emotion_id'
for i, (e, eid) in enumerate(sorted(emotion2id.items()), 2):
    ws_map.cell(row=i, column=4, value=e)
    ws_map.cell(row=i, column=5, value=eid)

# fine_intent -> coarse_intent
ws_map['G1'] = 'fine_intent'
ws_map['H1'] = 'coarse_intent'
for i, (fi, ci) in enumerate(sorted(fine2coarse_intent.items()), 2):
    ws_map.cell(row=i, column=7, value=fi)
    ws_map.cell(row=i, column=8, value=ci)

# fine_intent -> intent_id
ws_map['J1'] = 'fine_intent'
ws_map['K1'] = 'intent_id'
for i, (fi, iid) in enumerate(sorted(fine2intent_id.items()), 2):
    ws_map.cell(row=i, column=10, value=fi)
    ws_map.cell(row=i, column=11, value=iid)

# coarse_intent -> coarse_intent_id
ws_map['M1'] = 'coarse_intent'
ws_map['N1'] = 'coarse_intent_id'
for i, (ci, cid) in enumerate(sorted(coarse_intent2id.items()), 2):
    ws_map.cell(row=i, column=13, value=ci)
    ws_map.cell(row=i, column=14, value=cid)

# coarse_emotion -> coarse_emotion_id
ws_map['P1'] = 'coarse_emotion'
ws_map['Q1'] = 'coarse_emotion_id'
for i, (ce, ceid) in enumerate(sorted(coarse_emotion2id.items()), 2):
    ws_map.cell(row=i, column=16, value=ce)
    ws_map.cell(row=i, column=17, value=ceid)

# state_matrix: coarse_intent,coarse_emotion -> state_id
ws_map['S1'] = 'ci_ce'
ws_map['T1'] = 'state_id'
for i, (sk, sid) in enumerate(sorted(state_matrix.items()), 2):
    ws_map.cell(row=i, column=19, value=sk)
    ws_map.cell(row=i, column=20, value=sid)

ws_map.sheet_state = 'hidden'

# --- Sheet: 下拉选项 (hidden) ---
ws_list = wb.create_sheet('_lists')
all_emotions = sorted(list(emotion2id.keys()))
all_coarse_emotions = ['正面', '中性', '负面']
all_coarse_intents = sorted(list(coarse_intent2id.keys()))

for i, v in enumerate(all_emotions, 1):
    ws_list.cell(row=i, column=1, value=v)
for i, v in enumerate(all_fine_intents, 1):
    ws_list.cell(row=i, column=2, value=v)
ws_list.sheet_state = 'hidden'

ne = len(all_emotions)
nfi = len(all_fine_intents)

# --- Sheet: 数据 (main) ---
ws_data = wb.active
ws_data.title = '数据'

# Column layout: A=text, B=emotion, C=emotion_id, D=coarse_emotion, E=fine_intent, F=intent_id, G=coarse_intent, H=state_id, I=source, J=confidence
hdr_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
hdr_font = Font(color='FFFFFF', bold=True)
formula_fill = PatternFill(start_color='E2EFDA', end_color='E2EFDA', fill_type='solid')  # green = auto
manual_fill = PatternFill(start_color='FFF2CC', end_color='FFF2CC', fill_type='solid')  # orange = manual
bdr = Border(left=Side('thin'), right=Side('thin'), top=Side('thin'), bottom=Side('thin'))
center = Alignment(horizontal='center')

headers = ['text', 'emotion', 'emotion_id', 'coarse_emotion', 'fine_intent', 'intent_id', 'coarse_intent', 'state_id', 'source', 'confidence']
# Type: manual / formula
col_types = ['manual', 'manual', 'formula', 'formula', 'manual', 'formula', 'formula', 'formula', 'manual', 'manual']

for j, (h, t) in enumerate(zip(headers, col_types), 1):
    c = ws_data.cell(row=1, column=j, value=h)
    c.fill = hdr_fill
    c.font = hdr_font
    c.border = bdr
    c.alignment = center

last = len(rows) + 1

# Write data + formulas
for i, row in enumerate(rows, 2):
    r = i  # row number in excel

    # A: text (manual)
    c = ws_data.cell(row=r, column=1, value=row['text'])
    c.border = bdr

    # B: emotion (manual, dropdown)
    c = ws_data.cell(row=r, column=2, value=row['emotion'])
    c.border = bdr
    c.fill = manual_fill

    # C: emotion_id (formula: VLOOKUP emotion -> emotion_id)
    c = ws_data.cell(row=r, column=3)
    c.value = f'=IFERROR(VLOOKUP(B{r},_mapping!$D$2:$E$8,2,FALSE),"")'
    c.border = bdr
    c.fill = formula_fill
    c.alignment = center

    # D: coarse_emotion (formula: VLOOKUP emotion -> coarse_emotion)
    c = ws_data.cell(row=r, column=4)
    c.value = f'=IFERROR(VLOOKUP(B{r},_mapping!$A$2:$B$8,2,FALSE),"")'
    c.border = bdr
    c.fill = formula_fill
    c.alignment = center

    # E: fine_intent (manual, dropdown)
    c = ws_data.cell(row=r, column=5, value=row['fine_intent'])
    c.border = bdr
    c.fill = manual_fill

    # F: intent_id (formula: VLOOKUP fine_intent -> intent_id)
    c = ws_data.cell(row=r, column=6)
    c.value = f'=IFERROR(VLOOKUP(E{r},_mapping!$J$2:$K$22,2,FALSE),"")'
    c.border = bdr
    c.fill = formula_fill
    c.alignment = center

    # G: coarse_intent (formula: VLOOKUP fine_intent -> coarse_intent)
    c = ws_data.cell(row=r, column=7)
    c.value = f'=IFERROR(VLOOKUP(E{r},_mapping!$G$2:$H$22,2,FALSE),"")'
    c.border = bdr
    c.fill = formula_fill
    c.alignment = center

    # H: state_id (formula: VLOOKUP coarse_intent+coarse_emotion -> state_id)
    c = ws_data.cell(row=r, column=8)
    c.value = f'=IFERROR(VLOOKUP(G{r}&","&D{r},_mapping!$S$2:$T$20,2,FALSE),"")'
    c.border = bdr
    c.fill = formula_fill
    c.alignment = center

    # I: source (manual)
    c = ws_data.cell(row=r, column=9, value=row['source'])
    c.border = bdr

    # J: confidence (manual)
    c = ws_data.cell(row=r, column=10, value=row['confidence'])
    c.border = bdr

# Dropdown validations
from openpyxl.worksheet.datavalidation import DataValidation

dv_e = DataValidation(type='list', formula1=f'_lists!$A$1:$A${ne}', allow_blank=False)
dv_e.error = '请从列表选择 emotion'
ws_data.add_data_validation(dv_e)
dv_e.add(f'B2:B{last}')

dv_fi = DataValidation(type='list', formula1=f'_lists!$B$1:$B${nfi}', allow_blank=False)
dv_fi.error = '请从列表选择 fine_intent'
ws_data.add_data_validation(dv_fi)
dv_fi.add(f'E2:E{last}')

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
ws_data.freeze_panes = 'A2'

wb.save(out)
print(f'Saved: {out}')
print(f'Rows: {len(rows)}')
print()
print('=== Excel Layout ===')
print('Manual (editable, dropdown):  emotion(B), fine_intent(E)')
print('Formula (auto, green bg):   emotion_id(C), coarse_emotion(D), intent_id(F), coarse_intent(G), state_id(H)')
print()
print('You only need to edit B(emotion) and E(fine_intent).')
print('Everything else recalculates automatically.')
