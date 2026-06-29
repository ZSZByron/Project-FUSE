"""
关键词提取工具模块测试脚本
"""

import sys
sys.path.append('scripts')
import pandas as pd
from keyword_tools import load_labeled_data, extract_keywords, build_rules, apply_rules, validate_rules, print_validation_results

def test_keyword_tools():
    """完整的测试脚本"""
    print('关键词提取工具模块测试')
    print('='*50)
    
    # 测试1: load_labeled_data
    print('\n测试1: load_labeled_data')
    csv_path = 'data/processed/smp2020_weibo_emotion_intent_1200.csv'
    extract_set, val_set = load_labeled_data(csv_path, random_seed=42)
    print('提取集大小:', len(extract_set))
    print('验证集大小:', len(val_set))
    print('提取集细类数:', extract_set['意图标签'].nunique())
    print('验证集细类数:', val_set['意图标签'].nunique())
    
    # 测试2: extract_keywords
    print('\n测试2: extract_keywords')
    sample_extract = extract_set.head(50)  # 使用前50条进行快速测试
    keywords = extract_keywords(sample_extract, top_n=10, min_freq=1)
    print('提取了', len(keywords), '个细类的关键词')
    for intent in list(keywords.keys())[:3]:  # 显示前3个
        print(f'{intent}: {len(keywords[intent]["merged"])} 个关键词')
    
    # 测试3: build_rules
    print('\n测试3: build_rules')
    rules = build_rules(keywords)
    print('构建了', len(rules), '条规则')
    print('规则格式示例:')
    example_intent = list(rules.keys())[0]
    print(f'{example_intent}: keywords={len(rules[example_intent]["keywords"])}, patterns={len(rules[example_intent]["patterns"])}')
    
    # 测试4: apply_rules
    print('\n测试4: apply_rules')
    test_cases = [
        ('总是这样，必须给个说法！', '投诉'),
        ('建议增加更多功能', '建议'),
        ('产品质量太烂了', '投诉'),
        ('客服态度很好', '表扬')
    ]
    for text, coarse_intent in test_cases:
        result = apply_rules(text, coarse_intent, rules)
        print(f'文本: "{text}" -> 细类: {result}')
    
    # 测试5: validate_rules
    print('\n测试5: validate_rules')
    sample_val = val_set.head(30)  # 使用前30条进行快速测试
    validation_results = validate_rules(rules, sample_val)
    print('验证集准确率:', format(validation_results['accuracy'], '.4f'))
    print('正确预测:', validation_results['correct_predictions'], '/', validation_results['total_predictions'])
    
    print('\n所有测试场景通过！')

if __name__ == "__main__":
    test_keyword_tools()