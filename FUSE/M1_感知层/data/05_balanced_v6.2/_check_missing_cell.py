import json, sys
sys.stdout.reconfigure(encoding='utf-8')
from collections import defaultdict

counts = defaultdict(int)
with open(r'FUSE/balanced_v6/balanced_v5_repaired.jsonl', encoding='utf-8') as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            key = r['fine_intent'] + '_' + r['emotion']
            counts[key] += 1

fi_list = ['观点-指责','观点-批评','观点-抱怨','观点-赞扬','建议-建议','建议-呼吁','资讯-分享','资讯-推测','资讯-求证','资讯-提问','表达-抒发','表达-吐槽','表达-调侃']
emo_list = ['angry','fear','happy','neutral','sad','surprise']

print(f"v5 cells with data: {len(counts)}")
for fi in fi_list:
    for emo in emo_list:
        cell = fi + '_' + emo
        if cell not in counts:
            print(f"MISSING: {cell}")
