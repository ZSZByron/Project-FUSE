#!/usr/bin/env python3
"""
FUSE 批量标注脚本
使用AUGMENTED模型对SMP数据进行批量标注
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Dict, List, Tuple, Optional
from collections import Counter
import argparse
from dotenv import load_dotenv

load_dotenv()

# 设置中文字体支持
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# 必须在导入transformers之前设置镜像
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

# 为了避免Unicode编码问题，我们创建一个简单的包装器来加载模型
class SafePredictor:
    """FUSE模型预测器 - Windows兼容版本"""
    
    def __init__(self, checkpoint_path: str, label_maps_path: str, device: str = None):
        # 设置全局环境以避免Unicode问题
        os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
        
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint_path = Path(checkpoint_path)
        self.label_maps_path = Path(label_maps_path)
        
        print("Loading model from:", checkpoint_path)
        print("Loading labels from:", label_maps_path)
        print("Device:", self.device)
        
        # 加载标签映射
        with open(self.label_maps_path, 'r', encoding='utf-8') as f:
            self.label_maps = json.load(f)
        
        self.id2emotion = {v: k for k, v in self.label_maps['emotion2id'].items()}
        self.id2intent = {v: k for k, v in self.label_maps['intent2id'].items()}
        
        # 动态导入以避免全局编码问题
        from model import MTLBertModel
        from transformers import BertTokenizer
        
        self.model = MTLBertModel.from_pretrained(self.checkpoint_path)
        self.tokenizer = BertTokenizer.from_pretrained(self.checkpoint_path)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print("Model loaded successfully")
        print(f"   - Emotions: {len(self.id2emotion)} classes")
        print(f"   - Intents: {len(self.id2intent)} classes")
    
    def predict_texts(self, texts: List[str], batch_size: int = 32) -> Dict:
        """批量预测文本"""
        emotion_preds = []
        intent_preds = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt"
            )
            
            input_ids = encoded['input_ids'].to(self.device)
            attention_mask = encoded['attention_mask'].to(self.device)
            
            # 预测
            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                emotion_logits = outputs['emotion_logits']
                intent_logits = outputs['intent_logits']
            
            # 获取预测类别
            batch_emotion_preds = torch.argmax(emotion_logits, dim=-1).cpu().numpy()
            batch_intent_preds = torch.argmax(intent_logits, dim=-1).cpu().numpy()
            
            emotion_preds.extend(batch_emotion_preds.tolist())
            intent_preds.extend(batch_intent_preds.tolist())
        
        return {
            'emotion_preds': emotion_preds,
            'intent_preds': intent_preds,
            'emotion_labels': [self.id2emotion[p] for p in emotion_preds],
            'intent_labels': [self.id2intent[p] for p in intent_preds],
        }


def load_label_maps(label_maps_path: str) -> Dict:
    """加载标签映射"""
    with open(label_maps_path, 'r', encoding='utf-8') as f:
        label_maps = json.load(f)
    return label_maps


def get_coarse_emotion(emotion_id: int, label_maps: Dict) -> str:
    """获取粗粒度情绪标签"""
    id2emotion = {v: k for k, v in label_maps['emotion2id'].items()}
    emotion = id2emotion[emotion_id]
    return label_maps['fine2coarse_emotion'][emotion]


def get_coarse_intent(intent_id: int, label_maps: Dict) -> str:
    """获取粗粒度意图标签"""
    if intent_id == -100:
        return "其它"
    id2intent = {v: k for k, v in label_maps['intent2id'].items()}
    intent = id2intent[intent_id]
    return intent


def calculate_state_id(coarse_intent: str, coarse_emotion: str, label_maps: Dict) -> int:
    """根据粗粒度意图和情绪计算state_id"""
    key = f"{coarse_intent},{coarse_emotion}"
    return label_maps['state_matrix'][key]


def load_smp_clean_data(input_path: str) -> pd.DataFrame:
    """加载清洗后的SMP数据"""
    return pd.read_csv(input_path)


def main():
    parser = argparse.ArgumentParser(description='FUSE批量标注脚本')
    parser.add_argument('--input', type=str, required=True,
                       help='输入CSV文件路径 (smp_clean.csv)')
    parser.add_argument('--output', type=str, required=True,
                       help='输出CSV文件路径 (smp_labeled_raw.csv)')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/augmented/best_model_augmented',
                       help='模型检查点路径')
    parser.add_argument('--label-maps', type=str, default='configs/label_maps.json',
                       help='标签映射文件路径')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='批量大小')
    parser.add_argument('--device', type=str, default=None,
                       help='计算设备 (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 转换相对路径为绝对路径
    if not Path(args.checkpoint).is_absolute():
        args.checkpoint = str(project_root / args.checkpoint)
    if not Path(args.label_maps).is_absolute():
        args.label_maps = str(project_root / args.label_maps)
    
    print("Starting FUSE Batch Prediction")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Model: {args.checkpoint}")
    print(f"Label Maps: {args.label_maps}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Device: {args.device}")
    
    # 检查输入文件
    if not Path(args.input).exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # 创建输出目录
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print("Loading data...")
    df = load_smp_clean_data(args.input)
    print(f"   Total rows: {len(df)}")
    
    # 统计来源分布
    source_counts = df['source'].value_counts()
    print("   Source distribution:")
    for source, count in source_counts.items():
        print(f"     {source}: {count} rows")
    
    # 加载标签映射
    print("Loading label mappings...")
    label_maps = load_label_maps(args.label_maps)
    
    # 初始化预测器
    print("Initializing predictor...")
    predictor = SafePredictor(
        checkpoint_path=args.checkpoint,
        label_maps_path=args.label_maps,
        device=args.device
    )
    
    # 准备文本列表
    texts = df['text'].tolist()
    print(f"Total texts to predict: {len(texts)}")
    
    # 批量预测
    print("Running batch prediction...")
    predictions = predictor.predict_texts(texts, batch_size=args.batch_size)
    
    # 提取预测结果
    emotion_preds = predictions['emotion_preds']
    intent_preds = predictions['intent_preds']
    emotion_labels = predictions['emotion_labels']
    intent_labels = predictions['intent_labels']
    
    print(f"   Predicted emotions: {len(emotion_preds)}")
    print(f"   Predicted intents: {len(intent_preds)}")
    
    # 计算置信度
    print("Computing confidence scores...")
    confidence_texts = texts[:min(100, len(texts))]
    
    if len(confidence_texts) > 0:
        # 获取logits并计算softmax置信度
        encoded = predictor.tokenizer(
            confidence_texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        
        input_ids = encoded['input_ids'].to(predictor.device)
        attention_mask = encoded['attention_mask'].to(predictor.device)
        
        with torch.no_grad():
            outputs = predictor.model(input_ids=input_ids, attention_mask=attention_mask)
            emotion_logits = outputs['emotion_logits']
            intent_logits = outputs['intent_logits']
            
            # 计算softmax置信度
            emotion_probs = torch.softmax(emotion_logits, dim=-1)
            intent_probs = torch.softmax(intent_logits, dim=-1)
            
            emo_confidences = torch.max(emotion_probs, dim=-1)[1].cpu().numpy()
            int_confidences = torch.max(intent_probs, dim=-1)[1].cpu().numpy()
            
        # 扩展到全部数据
        emo_confidence_full = [0.5] * len(df)
        int_confidence_full = [0.5] * len(df)
        
        for i in range(min(len(emo_confidences), len(df))):
            emo_confidence_full[i] = float(emotion_probs[i][emotion_preds[i]].item())
            int_confidence_full[i] = float(intent_probs[i][intent_preds[i]].item())
    else:
        emo_confidence_full = [0.5] * len(df)
        int_confidence_full = [0.5] * len(df)
    
    # 构建结果DataFrame
    results = []
    for i, row in df.iterrows():
        # SMP2020特殊处理：使用原始smp_emotion覆盖模型预测
        if row['source'] == 'smp2020' and pd.notna(row['smp_emotion']):
            pred_emotion = row['smp_emotion']
            pred_emotion_id = label_maps['emotion2id'][pred_emotion]
        else:
            pred_emotion = emotion_labels[i]
            pred_emotion_id = emotion_preds[i]
        
        pred_intent = intent_labels[i]
        pred_intent_id = intent_preds[i]
        
        # 计算粗粒度标签
        coarse_emotion = get_coarse_emotion(pred_emotion_id, label_maps)
        coarse_intent = get_coarse_intent(pred_intent_id, label_maps)
        
        # 计算state_id
        state_id = calculate_state_id(coarse_intent, coarse_emotion, label_maps)
        
        results.append({
            'smp_id': row.get('smp_id', f'row_{i}'),
            'text': row['text'],
            'source': row['source'],
            'smp_emotion': row.get('smp_emotion', None),
            'pred_emotion': pred_emotion,
            'pred_emotion_id': pred_emotion_id,
            'emo_confidence': emo_confidence_full[i],
            'pred_intent': pred_intent,
            'pred_intent_id': pred_intent_id,
            'int_confidence': int_confidence_full[i],
            'coarse_emotion': coarse_emotion,
            'coarse_intent': coarse_intent,
            'state_id': state_id
        })
    
    # 创建结果DataFrame
    result_df = pd.DataFrame(results)
    
    # 保存结果
    print(f"Saving results to {args.output}")
    result_df.to_csv(args.output, index=False)
    
    # 打印统计信息
    print("\nPrediction Statistics:")
    print("=" * 50)
    
    # 来源分布
    print("\nSource Distribution:")
    source_dist = result_df['source'].value_counts()
    for source, count in source_dist.items():
        print(f"   {source}: {count} rows")
    
    # 情绪分布
    print("\nEmotion Distribution:")
    emotion_dist = result_df['pred_emotion'].value_counts()
    for emotion, count in emotion_dist.items():
        print(f"   {emotion}: {count} rows")
    
    # 意图分布
    print("\nIntent Distribution:")
    intent_dist = result_df['pred_intent'].value_counts()
    for intent, count in intent_dist.items():
        print(f"   {intent}: {count} rows")
    
    # 粗粒度情绪分布
    print("\nCoarse Emotion Distribution:")
    coarse_emotion_dist = result_df['coarse_emotion'].value_counts()
    for emotion, count in coarse_emotion_dist.items():
        print(f"   {emotion}: {count} rows")
    
    # 粗粒度意图分布
    print("\nCoarse Intent Distribution:")
    coarse_intent_dist = result_df['coarse_intent'].value_counts()
    for intent, count in coarse_intent_dist.items():
        print(f"   {intent}: {count} rows")
    
    # State ID分布
    print("\nState ID Distribution:")
    state_dist = result_df['state_id'].value_counts().sort_index()
    for state_id, count in state_dist.items():
        print(f"   State {state_id}: {count} rows")
    
    # 置信度统计
    print("\nConfidence Statistics:")
    print(f"   Emotion confidence - Mean: {result_df['emo_confidence'].mean():.3f}, "
          f"Median: {result_df['emo_confidence'].median():.3f}")
    print(f"   Intent confidence - Mean: {result_df['int_confidence'].mean():.3f}, "
          f"Median: {result_df['int_confidence'].median():.3f}")
    
    # 低置信度统计
    low_emo = (result_df['emo_confidence'] < 0.5).sum()
    low_int = (result_df['int_confidence'] < 0.5).sum()
    print(f"   Low confidence emotion predictions (< 0.5): {low_emo} rows")
    print(f"   Low confidence intent predictions (< 0.5): {low_int} rows")
    
    print(f"\nBatch prediction completed successfully!")
    print(f"   Total rows processed: {len(result_df)}")
    print(f"   Output saved to: {args.output}")


if __name__ == "__main__":
    main()