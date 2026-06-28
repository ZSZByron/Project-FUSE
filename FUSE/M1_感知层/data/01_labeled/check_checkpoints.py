import json, sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

for v in [1, 2, 3]:
    try:
        path = f'H:/AI chat/FUSE/M1_感知层/data/01_labeled/deepseek/calibration_checkpoint_v{v}.json'
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        n = len(data.get('results', []))
        idx = data.get('next_index', 0)
        print(f'v{v}: {n} results, next_index={idx}')
    except Exception as e:
        print(f'v{v}: ERROR {e}')
