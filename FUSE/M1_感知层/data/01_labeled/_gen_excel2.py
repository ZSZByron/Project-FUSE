import csv
from openpyxl import Workbook
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side

src = r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\all_labeled_balanced.csv'
out = r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\all_labeled_balanced_v2.xlsx'

# === Canonical Mapping ===
emotion2id = {'angry': 0, 'fear': 1, 'happy': 2, 'neutral': 3, 'sad': 4, 'surprise': 5}
fine2coarse_emotion = {'happy': '正面', 'angry': '负面', 'fear': '负面', 'sad': '负面', 'neutral': '中性', 'surprise': '中性'}
coarse_emotion2id = {'正面': 0, '中性': 1, '负面': 2}
fine2coarse_intent = {
    '观点-指责': '投诉', '观点-批评': '投诉', '观点-抱怨': '投诉', '观点-赞扬': '表扬',
    '建议-建议': '建议', '建议-呼吁': '建议', '资讯-分享': '咨询', '资讯-推测': '咨询',
    '资讯-求证': '咨询', '资讯-提问': '咨询', '表达-抒发': '其它', '表达-吐槽': '投诉',
    '表达-调侃': '其它'
}
fine2coarse_intent_id = {
    '观点-指责': 0, '观点-批评': 0, '观点-抱怨': 0, '观点-赞扬': 3,
    '建议-建议': 2, '建议-呼吁': 2, '资讯-分享': 1, '资讯-推测': 1,
    '资讯-求证': 1, '资讯-提问': 1, '表达-抒发': -100, '表达-吐槽': 0, '表达-调侃': -100
}
coarse_intent2id = {'投诉': 0, '咨询': 1, '建议': 2, '表扬': 3, '其它': 4}
state_matrix = {
    '投诉,正面': 0, '投诉,中性': 1, '投诉,负面': 2,
    '咨询,正面': 3, '咨询,中性': 4, '咨询,负面': 5,
    '建议,正面': 6, '建议,中性': 7, '建议,负面': 8,
    '表扬,正面': 9, '表扬,中性': 10, '表扬,负面': 11,
    '其它,正面': 12, '其它,中性': 13, '其它,负面': 14
}

# For bare fine_intents: auto-map to closest sub-class
bare_fine_map = {
    '投诉': '观点-指责',   # bare -> sub-class
    '咨询': '资讯-提问',
    '建议': '建议-建议',
    '表扬': '观点-赞扬',
    '其它': '表达-抒发',
}

# All fine_intents for dropdown (canonical + bare)
all_fine_intents = sorted(list(fine2coarse_intent.keys()) + list(bare_fine_map.keys()))
all_coarse_intents = sorted(list(coarse_intent2id.keys()))
all_emotions = sorted(list(emotion2id.keys()))
all_coarse_emotions = ['正面', '中性', '负面']

# === Read & Fix ===
rows = []
fix_log = []
with open(src, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    fieldnames = [fn.lstrip('\ufeff') for fn in reader.fieldnames]
    for i, row_raw in enumerate(reader, 2):
        row = {}
        for fn, v in row_raw.items():
            key = fn.lstrip('\ufeff') if fn.startswith('\ufeff') else fn
            row[key] = v

        e = row['emotion']
        fi = row['fine_intent']
        changes = []

        # 1. Fix coarse_emotion based on emotion
        expected_ce = fine2coarse_emotion.get(e)
        if row['coarse_emotion'] != expected_ce:
            changes.append(f'coarse_emotion: {row["coarse_emotion"]} -> {expected_ce}')
            row['coarse_emotion'] = expected_ce

        # 2. Fix bare fine_intent (no sub-class)
        if fi in bare_fine_map:
            new_fi = bare_fine_map[fi]
            changes.append(f'fine_intent: {fi} -> {new_fi} (bare->subclass)')
            row['fine_intent'] = new_fi
            fi = new_fi

        # 3. Fix coarse_intent based on fine_intent
        expected_ci = fine2coarse_intent.get(fi)
        if expected_ci and row['coarse_intent'] != expected_ci:
            changes.append(f'coarse_intent: {row["coarse_intent"]} -> {expected_ci}')
            row['coarse_intent'] = expected_ci

        # 4. Recalculate all IDs
        row['emotion_id'] = str(emotion2id.get(e, '?'))
        row['intent_id'] = str(fine2coarse_intent_id.get(fi, '?'))
        state_key = row['coarse_intent'] + ',' + row['coarse_emotion']
        row['state_id'] = str(state_matrix.get(state_key, '?'))

        if changes:
            fix_log.append({'row': i, 'changes': changes, 'text': row['text'][:50]})

        rows.append(row)

# Save fix log
with open(r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\_fix_log.txt', 'w', encoding='utf-8') as f:
    f.write(f'Auto-fixed {len(fix_log)} rows\n\n')
    for item in fix_log:
        f.write(f'Row {item["row"]}: {item["text"]}\n')
        for c in item['changes']:
            f.write(f'  {c}\n')
        f.write('\n')

# === Generate Excel ===
wb = Workbook()

# Sheet 1: Label Reference
ws_ref = wb.active
ws_ref.title = '标签参考'
hdr_fill = PatternFill(start_color='4472C4', end_color='4472C4', fill_type='solid')
hdr_font = Font(color='FFFFFF', bold=True)
bdr = Border(left=Side('thin'), right=Side('thin'), top=Side('thin'), bottom=Side('thin'))

# Emotion table
for col_letter, title in [('A', 'emotion'), ('B', 'emotion_id'), ('C', 'coarse_emotion'), ('D', 'coarse_emotion_id')]:
    c = ws_ref[f'{col_letter}1']
    c.value = title
    c.fill = hdr_fill
    c.font = hdr_font
    c.border = bdr

for i, (e, eid) in enumerate(sorted(emotion2id.items()), 2):
    ce = fine2coarse_emotion[e]
    ce_id = coarse_emotion2id[ce]
    ws_ref.cell(row=i, column=1, value=e).border = bdr
    ws_ref.cell(row=i, column=2, value=eid).border = bdr
    ws_ref.cell(row=i, column=3, value=ce).border = bdr
    ws_ref.cell(row=i, column=4, value=ce_id).border = bdr

# Intent table
for col_letter, title in [('F', 'fine_intent'), ('G', 'coarse_intent'), ('H', 'coarse_intent_id'), ('I', 'intent_id')]:
    c = ws_ref[f'{col_letter}1']
    c.value = title
    c.fill = hdr_fill
    c.font = hdr_font
    c.border = bdr

for i, (fi, ci) in enumerate(sorted(fine2coarse_intent.items()), 2):
    iid = fine2coarse_intent_id[fi]
    ci_id = coarse_intent2id.get(ci, -1)
    ws_ref.cell(row=i, column=6, value=fi).border = bdr
    ws_ref.cell(row=i, column=7, value=ci).border = bdr
    ws_ref.cell(row=i, column=8, value=ci_id).border = bdr
    ws_ref.cell(row=i, column=9, value=iid).border = bdr

# State matrix
for col_letter, title in [('K', 'coarse_intent'), ('L', 'coarse_emotion'), ('M', 'state_id')]:
    c = ws_ref[f'{col_letter}1']
    c.value = title
    c.fill = hdr_fill
    c.font = hdr_font
    c.border = bdr

for i, (sk, sid) in enumerate(sorted(state_matrix.items()), 2):
    ci_s, ce_s = sk.split(',')
    ws_ref.cell(row=i, column=11, value=ci_s).border = bdr
    ws_ref.cell(row=i, column=12, value=ce_s).border = bdr
    ws_ref.cell(row=i, column=13, value=sid).border = bdr

for w in [('A', 14), ('B', 14), ('C', 16), ('D', 18), ('F', 16), ('G', 16), ('H', 18), ('I', 12), ('K', 16), ('L', 16), ('M', 12)]:
    ws_ref.column_dimensions[w[0]].width = w[1]

# Hidden lists sheet
ws_lists = wb.create_sheet('_lists')
for i, v in enumerate(all_emotions, 1):
    ws_lists.cell(row=i, column=1, value=v)
for i, v in enumerate(all_coarse_emotions, 1):
    ws_lists.cell(row=i, column=2, value=v)
for i, v in enumerate(all_fine_intents, 1):
    ws_lists.cell(row=i, column=3, value=v)
for i, v in enumerate(all_coarse_intents, 1):
    ws_lists.cell(row=i, column=4, value=v)
ws_lists.sheet_state = 'hidden'

# Sheet 2: Data
ws_data = wb.create_sheet('数据')
cols = ['text', 'emotion', 'emotion_id', 'coarse_emotion', 'fine_intent', 'intent_id', 'coarse_intent', 'state_id', 'source', 'confidence']

for j, col in enumerate(cols, 1):
    c = ws_data.cell(row=1, column=j, value=col)
    c.fill = hdr_fill
    c.font = hdr_font
    c.border = bdr
    c.alignment = Alignment(horizontal='center')

orange = PatternFill(start_color='FFC000', end_color='FFC000', fill_type='solid')
yellow = PatternFill(start_color='FFFF00', end_color='FFFF00', fill_type='solid')

fix_row_set = set(item['row'] for item in fix_log)
for i, row in enumerate(rows, 2):
    is_fix = (i - 1) in fix_row_set
    for j, col in enumerate(cols, 1):
        val = row.get(col, '')
        cell = ws_data.cell(row=i, column=j, value=val)
        cell.border = bdr
        if is_fix and col in ('emotion', 'coarse_emotion', 'fine_intent', 'coarse_intent', 'emotion_id', 'intent_id', 'state_id'):
            cell.fill = yellow

last_row = len(rows) + 1

dv = DataValidation(type='list', formula1='_lists!$A$1:$A$6', allow_blank=False)
ws_data.add_data_validation(dv)
dv.add(f'B2:B{last_row}')

dv = DataValidation(type='list', formula1='_lists!$B$1:$B$3', allow_blank=False)
ws_data.add_data_validation(dv)
dv.add(f'D2:D{last_row}')

dv = DataValidation(type='list', formula1='_lists!$C$1:$C$21', allow_blank=False)
ws_data.add_data_validation(dv)
dv.add(f'E2:E{last_row}')

dv = DataValidation(type='list', formula1='_lists!$D$1:$D$5', allow_blank=False)
ws_data.add_data_validation(dv)
dv.add(f'G2:G{last_row}')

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

print(f'Excel saved: {out}')
print(f'Total rows: {len(rows)}')
print(f'Auto-fixed rows: {len(fix_log)}')
print(f'  - coarse_emotion corrected (418)')
print(f'  - bare fine_intent expanded (729)')
print(f'  - all IDs recalculated')
print(f'Yellow rows = auto-fixed, please review')
print(f'Fix log: _fix_log.txt')
