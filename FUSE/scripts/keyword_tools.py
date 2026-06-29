"""
关键词提取基础工具模块
提供关键词提取、规则构建和验证功能
"""

import pandas as pd
import numpy as np
from collections import Counter
import json
import random
from typing import List, Dict, Tuple, Set, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import re

# 尝试导入jieba，如果失败则使用字符级分词
try:
    import jieba
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False


def load_labeled_data(csv_path: str, random_seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    加载标注CSV，按8:2分层抽样分成提取集和验证集
    
    Args:
        csv_path: CSV文件路径
        random_seed: 随机种子，保证可复现性
        
    Returns:
        Tuple[提取集, 验证集] (DataFrame格式)
    """
    # 读取CSV数据
    df = pd.read_csv(csv_path, encoding='utf-8')
    
    # 数据预处理：移除可能的空值
    df = df.dropna(subset=['文本', '情绪标签', '意图标签'])
    
    # 设置随机种子
    random.seed(random_seed)
    np.random.seed(random_seed)
    
    # 获取所有细粒度意图
    fine_intents = df['意图标签'].unique()
    
    extract_set = pd.DataFrame()
    val_set = pd.DataFrame()
    
    # 对每个细粒度意图进行分层抽样
    for intent in fine_intents:
        intent_data = df[df['意图标签'] == intent]
        
        # 8:2分层抽样
        extract_data, val_data = train_test_split(
            intent_data, 
            test_size=0.2, 
            random_state=random_seed,
            stratify=None  # 已经按意图过滤，这里不需要再次分层
        )
        
        extract_set = pd.concat([extract_set, extract_data])
        val_set = pd.concat([val_set, val_data])
    
    # 重置索引
    extract_set = extract_set.reset_index(drop=True)
    val_set = val_set.reset_index(drop=True)
    
    print(f"加载完成：")
    print(f"提取集样本数: {len(extract_set)}")
    print(f"验证集样本数: {len(val_set)}")
    print(f"提取集细类分布:")
    print(extract_set['意图标签'].value_counts().sort_index())
    print(f"验证集细类分布:")
    print(val_set['意图标签'].value_counts().sort_index())
    
    return extract_set, val_set


def _preprocess_text(text: str, use_jieba: bool = True) -> List[str]:
    """
    文本预处理，返回分词后的词列表
    
    Args:
        text: 输入文本
        use_jieba: 是否使用jieba分词
        
    Returns:
        分词后的词列表
    """
    if pd.isna(text) or text.strip() == "":
        return []
    
    # 基本清洗
    text = str(text).strip()
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)  # 保留中文、英文、数字
    text = re.sub(r'\s+', ' ', text).strip()
    
    if JIEBA_AVAILABLE and use_jieba:
        # 使用jieba分词
        words = list(jieba.cut(text))
    else:
        # 字符级分词（作为fallback）
        words = [char for char in text if char.strip()]
    
    return words


def extract_keywords(extract_set: pd.DataFrame, top_n: int = 50, min_freq: int = 3) -> Dict[str, Dict[str, List[str]]]:
    """
    从提取集按细粒度意图分组，提取各细类的特征关键词
    
    Args:
        extract_set: 提取集DataFrame
        top_n: 每种方法返回的前N个关键词
        min_freq: 最小词频阈值
        
    Returns:
        字典格式: {意图标签: {'tfidf': [...], 'frequency': [...], 'ngrams': [...], 'merged': [...]}}
    """
    # 从配置文件加载细粒度到粗粒度映射
    config_path = 'FUSE/configs/label_maps.json'
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            import json as json_lib
            config = json_lib.load(f)
            fine2coarse = config.get('fine2coarse_intent', {})
    except:
        # 如果配置文件加载失败，使用硬编码映射
        fine2coarse = {
            "观点-指责": "投诉",
            "观点-批评": "投诉", 
            "观点-抱怨": "投诉",
            "观点-赞扬": "表扬",
            "建议-建议": "建议",
            "建议-呼吁": "建议",
            "资讯-分享": "咨询",
            "资讯-推测": "咨询",
            "资讯-求证": "咨询",
            "资讯-提问": "咨询",
            "表达-抒发": "其它",
            "表达-吐槽": "投诉",
            "表达-调侃": "其它"
        }
    
    # 统计每个细粒度意图的文本
    intent_texts = {}
    for _, row in extract_set.iterrows():
        intent = row['意图标签']
        text = row['文本']
        if intent not in intent_texts:
            intent_texts[intent] = []
        intent_texts[intent].append(text)
    
    # 获取所有细粒度意图
    fine_intents = list(intent_texts.keys())
    
    # 为每个细粒度意图提取关键词
    all_keywords = {}
    
    for intent in fine_intents:
        # 获取当前意图的所有文本
        texts = intent_texts[intent]
        
        # 预处理所有文本
        all_processed_texts = []
        for text in texts:
            processed = _preprocess_text(text)
            all_processed_texts.append(' '.join(processed))
        
        # 1. TF-IDF方法：比较当前类vs其他类
        tfidf_keywords = _extract_tfidf_keywords(intent, fine_intents, intent_texts, top_n)
        
        # 2. 频率方法：当前类高频词
        freq_keywords = _extract_frequency_keywords(texts, min_freq, top_n)
        
        # 3. N-gram方法
        ngram_keywords = _extract_ngram_keywords(texts, min_freq, top_n)
        
        # 4. 合并方法并自动筛选
        merged_keywords = _merge_and_filter_keywords(
            tfidf_keywords, freq_keywords, ngram_keywords, 
            fine2coarse.get(intent, intent), all_processed_texts
        )
        
        all_keywords[intent] = {
            'tfidf': tfidf_keywords,
            'frequency': freq_keywords,
            'ngrams': ngram_keywords,
            'merged': merged_keywords
        }
        
        print(f"意图 {intent}: 提取了 {len(merged_keywords)} 个关键词")
    
    return all_keywords


def _extract_tfidf_keywords(target_intent: str, all_intents: List[str], 
                           intent_texts: Dict[str, List[str]], top_n: int) -> List[str]:
    """
    使用TF-IDF提取目标意图的区分性关键词
    
    Args:
        target_intent: 目标意图
        all_intents: 所有意图列表
        intent_texts: 意图到文本的映射
        top_n: 返回前N个关键词
        
    Returns:
        关键词列表
    """
    # 构建训练数据：目标类为正样本，其他类为负样本
    target_texts = [' '.join(_preprocess_text(text)) for text in intent_texts[target_intent]]
    
    # 合并其他类的文本作为负样本
    other_texts = []
    for intent in all_intents:
        if intent != target_intent:
            for text in intent_texts[intent]:
                processed = ' '.join(_preprocess_text(text))
                if processed.strip():
                    other_texts.append(processed)
    
    # 如果负样本太少，使用整个数据集作为背景
    if len(other_texts) < 10:
        # 创建全局背景文档
        all_other_texts = []
        for intent in all_intents:
            if intent != target_intent:
                for text in intent_texts[intent]:
                    all_other_texts.append(' '.join(_preprocess_text(text)))
        
        # 创建目标类的TF矩阵
        other_sample_size = min(100, len(all_other_texts)) if len(all_other_texts) > 0 else 0
        target_docs = target_texts + all_other_texts[:other_sample_size]
        labels = [1] * len(target_texts) + [0] * other_sample_size
    else:
        other_sample_size = min(100, len(other_texts))
        target_docs = target_texts + other_texts[:other_sample_size]
        labels = [1] * len(target_texts) + [0] * other_sample_size
    
    # 使用TF-IDF
    try:
        vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 3), min_df=1)
        tfidf_matrix = vectorizer.fit_transform(target_docs)
        
            # 获取目标类样本的平均TF-IDF分数
        target_indices = [i for i, label in enumerate(labels) if label == 1]
        if target_indices:
            target_matrix = tfidf_matrix[target_indices]
            target_avg_tfidf = np.array(target_matrix.mean(axis=0)).flatten()
            
            # 获取特征名称和对应的TF-IDF分数
            feature_names = vectorizer.get_feature_names_out()
            feature_scores = list(zip(feature_names, target_avg_tfidf))
            
            # 按分数排序，取前N个
            feature_scores.sort(key=lambda x: x[1], reverse=True)
            tfidf_keywords = [feature for feature, score in feature_scores[:top_n] if score > 0]
            
            return tfidf_keywords
    except Exception as e:
        print(f"TF-IDF提取失败: {e}")
    
    # 如果TF-IDF失败，返回空列表
    return []


def _extract_frequency_keywords(texts: List[str], min_freq: int, top_n: int) -> List[str]:
    """
    使用词频提取高频关键词
    
    Args:
        texts: 文本列表
        min_freq: 最小词频
        top_n: 返回前N个关键词
        
    Returns:
        关键词列表
    """
    # 统计词频
    word_counts = Counter()
    
    for text in texts:
        words = _preprocess_text(text)
        for word in words:
            if len(word) >= 2:  # 过滤单字词
                word_counts[word] += 1
    
    # 过滤低频词
    filtered_words = [word for word, count in word_counts.items() if count >= min_freq]
    
    # 按频率排序
    filtered_words.sort(key=lambda x: word_counts[x], reverse=True)
    
    return filtered_words[:top_n]


def _extract_ngram_keywords(texts: List[str], min_freq: int, top_n: int) -> List[str]:
    """
    提取bigram/trigram短语特征
    
    Args:
        texts: 文本列表
        min_freq: 最小词频
        top_n: 返回前N个关键词
        
    Returns:
        关键词列表
    """
    ngram_counts = Counter()
    
    for text in texts:
        words = _preprocess_text(text)
        
        # 生成bigram
        for i in range(len(words) - 1):
            bigram = f"{words[i]} {words[i+1]}"
            ngram_counts[bigram] += 1
        
        # 生成trigram
        for i in range(len(words) - 2):
            trigram = f"{words[i]} {words[i+1]} {words[i+2]}"
            ngram_counts[trigram] += 1
    
    # 过滤低频词
    filtered_ngrams = [ngram for ngram, count in ngram_counts.items() if count >= min_freq]
    
    # 按频率排序
    filtered_ngrams.sort(key=lambda x: ngram_counts[x], reverse=True)
    
    return filtered_ngrams[:top_n]


def _merge_and_filter_keywords(tfidf_keywords: List[str], freq_keywords: List[str], 
                              ngram_keywords: List[str], coarse_intent: str, 
                              all_texts: List[str]) -> List[str]:
    """
    合并三种方法的结果，自动筛选区分性强的词
    
    Args:
        tfidf_keywords: TF-IDF关键词
        freq_keywords: 频率关键词
        ngram_keywords: N-gram关键词
        coarse_intent: 粗粒度意图
        all_texts: 所有文本（用于计算全局频率）
        
    Returns:
        合并后的关键词列表
    """
    """
    合并三种方法的结果，自动筛选区分性强的词
    
    Args:
        tfidf_keywords: TF-IDF关键词
        freq_keywords: 频率关键词
        ngram_keywords: N-gram关键词
        coarse_intent: 粗粒度意图
        all_texts: 所有文本（用于计算全局频率）
        
    Returns:
        合并后的关键词列表
    """
    # 合并所有关键词
    all_keywords = set(tfidf_keywords + freq_keywords + ngram_keywords)
    
    # 计算全局词频
    global_word_counts = Counter()
    for text in all_texts:
        words = _preprocess_text(text)
        for word in words:
            global_word_counts[word] += 1
    
    total_words = sum(global_word_counts.values())
    
    # 筛选函数：计算一个词的区分度分数
    def calculate_discriminative_score(word: str) -> float:
        # 计算该词的文档频率
        doc_count = sum(1 for text in all_texts if word in text)
        doc_freq = doc_count / len(all_texts)
        
        # 计算词频
        word_freq = global_word_counts.get(word, 0) / total_words if total_words > 0 else 0
        
        # 评分标准：
        # 1. 避免过于常见的词（doc_freq < 0.5）
        # 2. 避免过于罕见的词（doc_freq > 0.01）
        # 3. 有一定的词频保证
        if doc_freq >= 0.5 or doc_freq <= 0.01:
            return 0
        
        # 词频权重：中等频率的词更好
        freq_score = min(word_freq * 1000, 1.0)  # 放大词频影响
        
        return freq_score
    
    # 计算每个关键词的区分度分数
    keyword_scores = {}
    for word in all_keywords:
        score = calculate_discriminative_score(word)
        keyword_scores[word] = score
    
    # 按分数排序
    sorted_keywords = sorted(keyword_scores.keys(), key=lambda x: keyword_scores[x], reverse=True)
    
    # 返回前20个最有区分度的词
    return sorted_keywords[:20]


def build_rules(keywords: Dict[str, Dict[str, List[str]]], 
                pattern_threshold: int = 3) -> Dict[str, Dict[str, List[str]]]:
    """
    构建关键词规则JSON格式
    
    Args:
        keywords: extract_keywords的输出结果
        pattern_threshold: 生成短语的最低词数
        
    Returns:
        规则字典，格式：{"意图-细类": {"keywords": [...], "patterns": [...]}}
    """
    rules = {}
    
    for intent, keyword_data in keywords.items():
        # 获取合并后的关键词
        merged_keywords = keyword_data.get('merged', [])
        
        # 从高频词和n-gram中提取可能的短语模式
        patterns = []
        
        # 从n-gram中提取短语（至少pattern_threshold个词组成的短语）
        ngrams = keyword_data.get('ngrams', [])
        for ngram in ngrams:
            words = ngram.split()
            if len(words) >= pattern_threshold:
                patterns.append(ngram)
        
        # 如果没有足够的n-gram短语，从高频词组合生成一些常见短语
        if len(patterns) < 5 and len(merged_keywords) >= 5:
            # 组合高频词生成2-3词短语
            for i in range(min(5, len(merged_keywords) - 1)):
                for j in range(i + 1, min(i + 3, len(merged_keywords))):
                    pattern = f"{merged_keywords[i]} {merged_keywords[j]}"
                    if pattern not in patterns:
                        patterns.append(pattern)
        
        # 规则格式
        rules[intent] = {
            "keywords": merged_keywords,
            "patterns": patterns
        }
    
    return rules


def apply_rules(text: str, coarse_intent: str, rules: Dict[str, Dict[str, List[str]]]) -> Optional[str]:
    """
    给定粗类和规则，返回细类
    
    Args:
        text: 输入文本
        coarse_intent: 粗粒度意图
        rules: 规则字典
        
    Returns:
        匹配的细粒度意图，如果无匹配则返回None
    """
    # 确保text是字符串类型
    if pd.isna(text):
        text = ""
    else:
        text = str(text)
    
    # 预处理文本
    processed_text = ' '.join(_preprocess_text(text))
    words = _preprocess_text(text)
    
    # 找到属于当前粗类意图的所有细类
    candidate_intents = []
    for intent, rule_data in rules.items():
        # 从规则或配置中获取粗类映射
        # 这里简化处理，假设规则中的intents就是我们要匹配的
        # 在实际应用中，应该从fine2coarse映射中获取
        intent_coarse = intent.split('-')[0] if '-' in intent else intent
        if intent_coarse == coarse_intent:
            candidate_intents.append((intent, rule_data))
    
    if not candidate_intents:
        return None
    
    # 对候选细类进行评分
    intent_scores = {}
    
    for intent, rule_data in candidate_intents:
        score = 0
        
        # 1. 短语匹配（更高优先级）
        patterns = rule_data.get('patterns', [])
        for pattern in patterns:
            if pattern in processed_text:
                score += 5  # 短语匹配权重更高
        
        # 2. 关键词匹配
        keywords = rule_data.get('keywords', [])
        keyword_matches = 0
        for keyword in keywords:
            if keyword in processed_text:
                keyword_matches += 1
        score += keyword_matches
        
        intent_scores[intent] = score
    
    # 按评分排序
    sorted_intents = sorted(intent_scores.items(), key=lambda x: x[1], reverse=True)
    
    # 返回评分最高的意图（如果评分>0）
    if sorted_intents and sorted_intents[0][1] > 0:
        return sorted_intents[0][0]
    
    return None


def validate_rules(rules: Dict[str, Dict[str, List[str]]], validation_set: pd.DataFrame) -> Dict[str, float]:
    """
    在验证集上计算准确率，输出分类报告
    
    Args:
        rules: 规则字典
        validation_set: 验证集DataFrame
        
    Returns:
        包含准确率和各类指标的字典
    """
    # 统计各类别样本数
    intent_counts = validation_set['意图标签'].value_counts()
    
    # 统计预测结果
    correct_predictions = 0
    total_predictions = len(validation_set)
    
    # 细粒度分类结果
    y_true = []
    y_pred = []
    
    # 从规则中获取粗细映射（简化处理）
    # 实际应用中应该从配置文件加载
    intent_coarse_map = {}
    for intent in rules.keys():
        if '-' in intent:
            coarse = intent.split('-')[0]
            intent_coarse_map[intent] = coarse
        else:
            intent_coarse_map[intent] = intent
    
    for _, row in validation_set.iterrows():
        true_intent = row['意图标签']
        text = row['文本']
        
        # 估计粗类意图（简化处理）
        # 实际应用中应该使用现有的分类器
        estimated_coarse = intent_coarse_map.get(true_intent, "投诉")
        
        # 应用规则
        predicted_intent = apply_rules(text, estimated_coarse, rules)
        
        y_true.append(true_intent)
        y_pred.append(predicted_intent if predicted_intent else "未知")
        
        if predicted_intent == true_intent:
            correct_predictions += 1
    
    # 计算总体准确率
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
    
    # 计算各类别的指标
    from sklearn.metrics import classification_report
    
    try:
        report = classification_report(y_true, y_pred, output_dict=True, zero_division='warn')
        
        return {
            "accuracy": float(accuracy),
            "classification_report": report,
            "sample_counts": intent_counts.to_dict(),
            "correct_predictions": correct_predictions,
            "total_predictions": total_predictions
        }
    except Exception as e:
        print(f"分类报告生成失败: {e}")
        
        # 返回基本信息
        return {
            "accuracy": float(accuracy),
            "classification_report": {},
            "sample_counts": intent_counts.to_dict(),
            "correct_predictions": correct_predictions,
            "total_predictions": total_predictions,
            "error": str(e)
        }


def print_validation_results(validation_results: Dict[str, float]):
    """打印验证结果的详细信息"""
    print("\n" + "="*50)
    print("关键词规则验证结果")
    print("="*50)
    print(f"总准确率: {validation_results['accuracy']:.4f}")
    print(f"总样本数: {validation_results['total_predictions']}")
    print(f"正确预测数: {validation_results['correct_predictions']}")
    
    print("\n各类别样本分布:")
    for intent, count in validation_results['sample_counts'].items():
        print(f"  {intent}: {count}")
    
    if 'classification_report' in validation_results and validation_results['classification_report']:
        print("\n详细分类报告:")
        report = validation_results['classification_report']
        
        # 打印每个类别的指标
        for intent in validation_results['sample_counts'].keys():
            if intent in report:
                metrics = report[intent]
                print(f"  {intent}:")
                print(f"    精确率: {metrics['precision']:.4f}")
                print(f"    召回率: {metrics['recall']:.4f}")
                print(f"    F1分数: {metrics['f1-score']:.4f}")
    
    if 'error' in validation_results:
        print(f"\n错误信息: {validation_results['error']}")


if __name__ == "__main__":
    # 简单测试示例
    print("关键词提取工具模块测试")
    print("="*30)
    
    # 测试数据
    test_texts = [
        "必须给个说法！这种服务太差了！",
        "产品质量太烂了，坚决投诉！",
        "希望能够改进这个功能",
        "建议增加更多选项",
        "客服态度很好，值得表扬",
        "快递服务太慢了，必须投诉"
    ]
    
    test_intents = [
        "观点-指责", "观点-指责", "建议-建议", 
        "建议-建议", "观点-赞扬", "观点-指责"
    ]
    
    # 创建测试数据集
    test_df = pd.DataFrame({
        '文本': test_texts,
        '情绪标签': ['angry'] * 6,
        '意图标签': test_intents
    })
    
    print("测试数据创建完成")
    print(test_df)