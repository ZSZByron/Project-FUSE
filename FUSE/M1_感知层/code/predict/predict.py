"""
FUSE 模型预测脚本
加载训练好的模型，对新数据进行预测，计算准确率
"""

import os  # 导入操作系统模块，用于环境变量设置
import sys  # 导入系统模块，用于路径操作
import json  # 导入JSON模块，用于读写配置和数据
import torch  # 导入PyTorch深度学习框架
import numpy as np  # 导入NumPy数值计算库
from pathlib import Path  # 导入路径处理模块
from tqdm import tqdm  # 导入进度条库
from torch.utils.data import DataLoader  # 导入PyTorch数据加载器
from typing import Dict, List  # 导入类型提示：字典和列表
from collections import Counter  # 导入计数器，用于统计分布
import pandas as pd  # 导入Pandas数据分析库
from sklearn.metrics import classification_report, confusion_matrix  # 导入分类评估指标
import seaborn as sns  # 导入Seaborn统计可视化库
import matplotlib.pyplot as plt  # 导入Matplotlib绘图库

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 设置中文字体，避免图表中文乱码
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 必须在导入transformers之前设置镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 设置HuggingFace国内镜像

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent  # 获取项目根目录（predict的上级）
sys.path.insert(0, str(project_root))  # 将项目根目录加入Python搜索路径
sys.path.insert(0, str(project_root / "src"))  # 将src目录也加入搜索路径

from model import MTLBertModel  # 导入多任务学习BERT模型类
from transformers import BertTokenizer  # 导入BERT分词器


class Predictor:
    """FUSE模型预测器"""

    def __init__(
        self,
        checkpoint_path: str,  # 模型检查点路径
        label_maps_path: str,  # 标签映射JSON路径
        device: str = None  # 计算设备，None则自动检测
    ):
        """
        Args:
            checkpoint_path: 模型检查点路径 (如 checkpoints/best_model)
            label_maps_path: label_maps.json 路径
            device: 设备 ('cuda', 'cpu', 或None自动检测)
        """
        if device is None:  # 未指定设备
            device = "cuda" if torch.cuda.is_available() else "cpu"  # 优先GPU，无GPU则CPU

        self.device = device  # 存储计算设备
        self.checkpoint_path = Path(checkpoint_path)  # 转换为Path对象
        self.label_maps_path = Path(label_maps_path)  # 转换为Path对象

        print(f"📁 Loading model from: {checkpoint_path}")  # 打印模型路径
        print(f"📁 Loading labels from: {label_maps_path}")  # 打印标签路径
        print(f"🔧 Device: {device}")  # 打印计算设备

        # 加载标签映射
        with open(self.label_maps_path, 'r', encoding='utf-8') as f:  # 读取标签映射JSON
            self.label_maps = json.load(f)  # 解析为字典

        self.id2emotion = {v: k for k, v in self.label_maps['emotion2id'].items()}  # 反转映射：ID→情感名
        self.id2intent = {v: k for k, v in self.label_maps['intent2id'].items()}  # 反转映射：ID→意图名

        # 加载模型和tokenizer（现在 checkpoint 已包含完整配置，直接加载即可）
        print(f"Loading model from checkpoint: {self.checkpoint_path}")  # 打印加载提示
        self.model = MTLBertModel.from_pretrained(self.checkpoint_path)  # 从检查点加载MTL模型
        self.tokenizer = BertTokenizer.from_pretrained(self.checkpoint_path)  # 从检查点加载分词器

        self.model = self.model.to(self.device)  # 将模型移至指定设备
        self.model.eval()  # 切换到评估模式（关闭dropout等）

        print(f"✅ Model loaded successfully")  # 打印加载成功
        print(f"   - Emotions: {len(self.id2emotion)} classes")  # 打印情感类别数
        print(f"   - Intents: {len(self.id2intent)} classes")  # 打印意图类别数

    def predict_texts(self, texts: List[str], batch_size: int = 32) -> Dict:  # 批量预测方法
        """
        批量预测文本

        Args:
            texts: 文本列表
            batch_size: 批量大小

        Returns:
            dict包含:
                - emotion_preds: emotion预测ID列表
                - intent_preds: intent预测ID列表
                - emotion_labels: emotion标签名称列表
                - intent_labels: intent标签名称列表
        """
        emotion_preds = []  # 初始化情感预测ID列表
        intent_preds = []  # 初始化意图预测ID列表

        # 分批处理
        for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):  # 按batch_size分批，显示进度条
            batch_texts = texts[i:i + batch_size]  # 取当前批次的文本切片

            # Tokenize
            encoded = self.tokenizer(
                batch_texts,  # 当前批次文本列表
                padding=True,  # 填充至等长
                truncation=True,  # 超长截断
                max_length=128,  # 最大序列长度128
                return_tensors="pt"  # 返回PyTorch张量
            )

            input_ids = encoded['input_ids'].to(self.device)  # 输入ID张量移至设备
            attention_mask = encoded['attention_mask'].to(self.device)  # 注意力掩码移至设备

            # 预测
            with torch.no_grad():  # 关闭梯度计算
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)  # 模型前向推理
                emotion_logits = outputs['emotion_logits']  # 获取情感logits (batch, num_emotions)
                intent_logits = outputs['intent_logits']  # 获取意图logits (batch, num_intents)

            # 获取预测类别
            batch_emotion_preds = torch.argmax(emotion_logits, dim=-1).cpu().numpy()  # 取每行最大值索引，转numpy
            batch_intent_preds = torch.argmax(intent_logits, dim=-1).cpu().numpy()  # 取每行最大值索引，转numpy

            emotion_preds.extend(batch_emotion_preds.tolist())  # 追加到总预测列表
            intent_preds.extend(batch_intent_preds.tolist())  # 追加到总预测列表

        return {
            'emotion_preds': emotion_preds,  # 所有情感预测ID
            'intent_preds': intent_preds,  # 所有意图预测ID
            'emotion_labels': [self.id2emotion[p] for p in emotion_preds],  # ID映射为情感名
            'intent_labels': [self.id2intent[p] for p in intent_preds],  # ID映射为意图名
        }

    def predict_file(
        self,
        input_path: str,  # 输入JSONL文件路径
        output_path: str = None,  # 输出JSONL路径，可选
        batch_size: int = 32  # 批量大小
    ) -> pd.DataFrame:  # 返回包含预测结果的DataFrame
        """
        从JSONL文件读取数据，预测并保存结果

        Args:
            input_path: 输入JSONL路径
            output_path: 输出JSONL路径 (可选)
            batch_size: 批量大小

        Returns:
            DataFrame包含预测结果
        """
        input_path = Path(input_path)  # 转换为Path对象

        print(f"\n📖 Loading data from: {input_path}")  # 打印数据加载提示

        # 读取数据
        data = []  # 存储所有JSON对象
        texts = []  # 存储所有文本
        true_emotions = []  # 存储真实情感标签（如果有的话）

        with open(input_path, 'r', encoding='utf-8') as f:  # 以UTF-8编码打开JSONL文件
            for line in f:  # 逐行读取
                obj = json.loads(line.strip())  # 解析每行为JSON对象
                data.append(obj)  # 添加到数据列表
                texts.append(obj['text'])  # 提取文本
                if 'emotion_label' in obj:  # 如果有真实情感标签
                    true_emotions.append(obj['emotion_label'])  # 记录真实标签

        print(f"📊 Total samples: {len(texts)}")  # 打印样本总数

        # 预测
        results = self.predict_texts(texts, batch_size=batch_size)  # 批量预测所有文本

        # 组合结果
        for i, obj in enumerate(data):  # 遍历每条数据
            obj['pred_emotion_id'] = results['emotion_preds'][i]  # 写入预测情感ID
            obj['pred_emotion'] = results['emotion_labels'][i]  # 写入预测情感名
            obj['pred_intent_id'] = results['intent_preds'][i]  # 写入预测意图ID
            obj['pred_intent'] = results['intent_labels'][i]  # 写入预测意图名

        # 转为DataFrame
        df = pd.DataFrame(data)  # 将数据列表转为Pandas DataFrame

        # 保存结果
        if output_path:  # 如果指定了输出路径
            output_path = Path(output_path)  # 转换为Path对象
            output_path.parent.mkdir(parents=True, exist_ok=True)  # 确保输出目录存在
            df.to_json(output_path, orient='records', force_ascii=False, lines=True)  # 保存为JSONL格式
            print(f"💾 Results saved to: {output_path}")  # 打印保存路径

        return df  # 返回DataFrame

    def evaluate_emotion(self, df: pd.DataFrame, output_dir: str = None) -> Dict:  # 评估情感预测结果
        """
        评估emotion预测结果（需要真实标签）

        Args:
            df: 包含 pred_emotion 和 emotion_label 的DataFrame
            output_dir: 结果保存目录

        Returns:
            评估指标字典
        """
        # 检查是否有真实标签
        if 'emotion_label' not in df.columns:  # 如果没有真实标签列
            print("⚠️  No ground truth labels found. Skipping evaluation.")  # 打印警告
            return {}  # 返回空字典

        # 转换标签为ID
        df['true_emotion_id'] = df['emotion_label'].map(self.label_maps['emotion2id'])  # 将标签名映射为ID

        # 过滤无效标签
        valid_df = df[df['true_emotion_id'].notna()]  # 过滤掉标签映射失败的行

        print(f"\n📈 Evaluating {len(valid_df)} samples with ground truth...")  # 打印评估样本数

        y_true = valid_df['true_emotion_id'].astype(int).values  # 真实标签ID数组
        y_pred = valid_df['pred_emotion_id'].values  # 预测标签ID数组

        # 计算准确率
        accuracy = (y_true == y_pred).mean()  # 计算整体准确率

        print(f"\n✅ Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")  # 打印准确率

        # 分类报告
        target_names = [self.id2emotion[i] for i in range(len(self.id2emotion))]  # 构建类别名列表
        report = classification_report(
            y_true, y_pred,  # 真实vs预测
            target_names=target_names,  # 类别名
            digits=4,  # 保留4位小数
            zero_division=0  # 零除时返回0而非报警
        )
        print("\n📋 Classification Report:")  # 打印分类报告标题
        print(report)  # 打印详细分类报告

        # 混淆矩阵
        cm = confusion_matrix(y_true, y_pred)  # 计算混淆矩阵
        print(f"\n🔢 Confusion Matrix:")  # 打印混淆矩阵标题
        print(cm)  # 打印混淆矩阵数值

        # 保存结果
        if output_dir:  # 如果指定了输出目录
            output_dir = Path(output_dir)  # 转换为Path对象
            output_dir.mkdir(parents=True, exist_ok=True)  # 确保目录存在

            # 保存分类报告
            with open(output_dir / 'emotion_report.txt', 'w', encoding='utf-8') as f:  # 创建报告文件
                f.write(f"Overall Accuracy: {accuracy:.4f}\n\n")  # 写入准确率
                f.write(report)  # 写入分类报告
                f.write(f"\n\nConfusion Matrix:\n{cm}")  # 写入混淆矩阵

            # 绘制混淆矩阵图
            plt.figure(figsize=(10, 8))  # 创建画布，大小10x8英寸
            sns.heatmap(
                cm,  # 混淆矩阵数据
                annot=True,  # 在格子中标注数值
                fmt='d',  # 数值格式为整数
                cmap='Blues',  # 蓝色配色方案
                xticklabels=target_names,  # X轴为预测标签
                yticklabels=target_names  # Y轴为真实标签
            )
            plt.title('Emotion Confusion Matrix')  # 设置图表标题
            plt.ylabel('True Label')  # 设置Y轴标签
            plt.xlabel('Predicted Label')  # 设置X轴标签
            plt.tight_layout()  # 自动调整布局
            plt.savefig(output_dir / 'emotion_confusion_matrix.png', dpi=150, bbox_inches='tight')  # 保存为PNG
            print(f"📊 Confusion matrix saved to: {output_dir / 'emotion_confusion_matrix.png'}")  # 打印保存路径

            # 统计预测分布
            pred_dist = Counter(valid_df['pred_emotion'])  # 统计预测情感分布
            true_dist = Counter(valid_df['emotion_label'])  # 统计真实情感分布

            print(f"\n📊 Prediction Distribution:")  # 打印分布标题
            for emo in target_names:  # 遍历每个情感类别
                pred_count = pred_dist.get(emo, 0)  # 预测数量
                true_count = true_dist.get(emo, 0)  # 真实数量
                print(f"   {emo:10s} | True: {true_count:3d} | Pred: {pred_count:3d}")  # 打印对比

        return {
            'accuracy': accuracy,  # 准确率
            'report': report,  # 分类报告文本
            'confusion_matrix': cm  # 混淆矩阵数组
        }


def main():  # 主函数
    """主函数"""
    import argparse  # 导入命令行参数解析模块

    parser = argparse.ArgumentParser(description='FUSE Model Prediction')  # 创建参数解析器
    parser.add_argument(
        '--input',  # 输入文件参数
        type=str,  # 字符串类型
        default='predict/data/test_new_200.jsonl',  # 默认测试文件路径
        help='Input JSONL file path'  # 帮助说明
    )
    parser.add_argument(
        '--checkpoint',  # 模型检查点参数
        type=str,  # 字符串类型
        default='checkpoints/best_model_fixed2',  # 默认检查点路径
        help='Model checkpoint path'  # 帮助说明
    )
    parser.add_argument(
        '--label-maps',  # 标签映射参数
        type=str,  # 字符串类型
        default='configs/label_maps.json',  # 默认标签映射路径
        help='Label maps JSON path'  # 帮助说明
    )
    parser.add_argument(
        '--output',  # 输出文件参数
        type=str,  # 字符串类型
        default='predict/results/predictions.jsonl',  # 默认输出路径
        help='Output JSONL file path'  # 帮助说明
    )
    parser.add_argument(
        '--results-dir',  # 结果目录参数
        type=str,  # 字符串类型
        default='predict/results',  # 默认结果目录
        help='Results directory for reports and plots'  # 帮助说明
    )
    parser.add_argument(
        '--batch-size',  # 批量大小参数
        type=int,  # 整数类型
        default=32,  # 默认批量大小
        help='Batch size for prediction'  # 帮助说明
    )
    parser.add_argument(
        '--device',  # 设备参数
        type=str,  # 字符串类型
        default=None,  # 默认自动检测
        help='Device (cuda/cpu, auto-detect if None)'  # 帮助说明
    )

    args = parser.parse_args()  # 解析命令行参数

    # 创建预测器
    predictor = Predictor(
        checkpoint_path=args.checkpoint,  # 传入检查点路径
        label_maps_path=args.label_maps,  # 传入标签映射路径
        device=args.device  # 传入设备
    )

    # 预测
    print("\n" + "="*60)  # 打印分隔线
    print("🚀 Starting prediction...")  # 打印预测开始提示
    print("="*60)  # 打印分隔线

    df = predictor.predict_file(
        input_path=args.input,  # 传入输入文件路径
        output_path=args.output,  # 传入输出文件路径
        batch_size=args.batch_size  # 传入批量大小
    )

    # 评估
    print("\n" + "="*60)  # 打印分隔线
    print("📊 Evaluating predictions...")  # 打印评估开始提示
    print("="*60)  # 打印分隔线

    metrics = predictor.evaluate_emotion(df, output_dir=args.results_dir)  # 执行情感预测评估

    print("\n" + "="*60)  # 打印分隔线
    print("✅ Done!")  # 打印完成提示
    print("="*60)  # 打印分隔线
    print(f"📁 Results saved to: {args.results_dir}")  # 打印结果目录
    print(f"📁 Predictions saved to: {args.output}")  # 打印预测文件路径


if __name__ == "__main__":
    main()  # 调用主函数
