import csv, json

src = r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\all_labeled_balanced.csv'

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
intent2id = {'投诉': 0, '咨询': 1, '建议': 2, '表扬': 3}
state_matrix = {
    '投诉,正面': 0, '投诉,中性': 1, '投诉,负面': 2,
    '咨询,正面': 3, '咨询,中性': 4, '咨询,负面': 5,
    '建议,正面': 6, '建议,中性': 7, '建议,负面': 8,
    '表扬,正面': 9, '表扬,中性': 10, '表扬,负面': 11,
    '其它,正面': 12, '其它,中性': 13, '其它,负面': 14
}

# All known fine_intents in data
all_fine = set()
# All fine_intents NOT in canonical mapping
unknown_fines = set()

# Count coarse_emotion mismatches per emotion
ce_mismatch_counts = {}
# Count intent_id issues per fine_intent  
iid_issues = {}

rows_data = []
with open(src, 'r', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for i, row in enumerate(reader, 2):
        rows_data.append(row)
        e = row['emotion']
        ce = row['coarse_emotion']
        fi = row['fine_intent']
        ci = row['coarse_intent']
        
        all_fine.add(fi)
        
        if fi not in fine2coarse_intent:
            unknown_fines.add(fi)
        
        # coarse_emotion mismatch
        expected_ce = fine2coarse_emotion.get(e)
        if ce != expected_ce:
            key = f'{e} -> has {ce}, should be {expected_ce}'
            ce_mismatch_counts[key] = ce_mismatch_counts.get(key, 0) + 1

report = []
report.append(f'Total rows: {len(rows_data)}')
report.append('')
report.append(f'=== All fine_intent values in data ({len(all_fine)}) ===')
for fi in sorted(all_fine):
    in_canon = 'YES' if fi in fine2coarse_intent else 'NO (NOT IN MAPPING)'
    report.append(f'  {fi}: {in_canon}')

report.append('')
report.append(f'=== Fine intents NOT in canonical mapping ({len(unknown_fines)}) ===')
for fi in sorted(unknown_fines):
    report.append(f'  {fi}')

report.append('')
report.append(f'=== coarse_emotion mismatches (total: {sum(ce_mismatch_counts.values())}) ===')
for k, v in sorted(ce_mismatch_counts.items(), key=lambda x: -x[1]):
    report.append(f'  {k}: {v} rows')

report.append('')
report.append(f'=== intent_id=0 rows where fine_intent is unknown ===')
unknown_iid_rows = []
for i, row in enumerate(rows_data, 2):
    fi = row['fine_intent']
    if fi not in fine2coarse_intent:
        unknown_iid_rows.append({
            'row': i,
            'text': row[list(row.keys())[0]][:60],
            'emotion': row['emotion'],
            'coarse_emotion': row['coarse_emotion'],
            'fine_intent': fi,
            'coarse_intent': row['coarse_intent'],
            'emotion_id': row['emotion_id'],
            'intent_id': row['intent_id'],
            'state_id': row['state_id'],
            'source': row['source'],
        })
report.append(f'  Total: {len(unknown_iid_rows)} rows')

# Group by fine_intent
fi_groups = {}
for r in unknown_iid_rows:
    fi = r['fine_intent']
    if fi not in fi_groups:
        fi_groups[fi] = []
    fi_groups[fi].append(r)

report.append('')
report.append('=== Breakdown by unknown fine_intent ===')
for fi, group in sorted(fi_groups.items()):
    report.append(f'  {fi}: {len(group)} rows')
    for r in group[:3]:
        report.append(f'    Row {r["row"]}: emotion={r["emotion"]}, coarse_emotion={r["coarse_emotion"]}, coarse_intent={r["coarse_intent"]}, source={r["source"]}')
    if len(group) > 3:
        report.append(f'    ... {len(group)-3} more')

out = r'H:\AI chat\FUSE\M1_感知层\data\01_labeled\_audit_report.txt'
with open(out, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report))

print('Report saved to', out)
# Also print summary
for line in report:
    print(line)
