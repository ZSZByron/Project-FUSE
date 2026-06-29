# 01_labeled - 标注数据

数据来源：GLM/DeepSeek LLM 自动标注 (intent + emotion)
- processed/: 主要标注产出 (all_labeled_balanced*.{jsonl,csv,xlsx}, smp_labeled*, smp_clean.csv)
- auto_outputs/: 自动标注中间产物 (augmented, augmented_data, auto_labeled)
- baseline/: 基线标注对比
- deepseek/: DeepSeek 标注结果
- scripts/: 全部标注/处理脚本 (deepseek_label.py, map_fine_intent.py, auto_label_pipeline*.py, keyword_*.py, task6_*.py 等)
总计：216 个文件
状态：标注数据，保留
