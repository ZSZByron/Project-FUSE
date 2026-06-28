"""
测试集评估脚本 - 加载训练好的检查点，在test.jsonl上评估模型性能

使用方法:
    python evaluate_test.py [mtl_best|final_model]

默认评估 mtl_best 检查点
"""

import os
from dotenv import load_dotenv
load_dotenv()

import sys
import json
from pathlib import Path

# 设置HuggingFace镜像（与train.py一致）
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from transformers import BertTokenizer

# 获取脚本目录并添加到路径（与train.py一致）
SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR / "src"))

from src.model import MTLBertModel
from src.dataset import MTLDataset, MTLDataCollator
from configs.training_config import TrainingConfig


def load_label_names(label_maps_path: Path):
    """
    从label_maps.json加载标签名称

    Returns:
        emotions: list[str] - 粗粒度情感标签 ["正面", "中性", "负面"]
        intents: list[str] - 粗粒度意图标签 ["投诉", "咨询", "建议", "表扬"]
    """
    with open(label_maps_path, 'r', encoding='utf-8') as f:
        label_maps = json.load(f)

    emotions = label_maps["coarse_emotion_list"]
    intents = label_maps["coarse_intent_list"][:4]  # 只取前4个，不含"其它"
    return emotions, intents


def print_classification_report(y_true, y_pred, label_names, task_name: str):
    """
    打印分类报告（支持中文标签）

    Args:
        y_true: 真实标签（已过滤-100）
        y_pred: 预测标签（对应位置）
        label_names: 标签名称列表
        task_name: 任务名称（"情感" 或 "意图"）
    """
    print(f"\n{'='*60}")
    print(f"{task_name}分类报告 (Classification Report)")
    print(f"{'='*60}")

    # 使用classification_report，digits=4显示4位小数
    report = classification_report(
        y_true,
        y_pred,
        target_names=label_names,
        digits=4,
        zero_division=0
    )
    print(report)

    # 计算并打印准确率和宏F1
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    print(f"准确率 (Accuracy): {acc:.4f}")
    print(f"宏F1 (Macro F1): {macro_f1:.4f}")


def print_confusion_matrix(y_true, y_pred, label_names, task_name: str):
    """
    打印混淆矩阵（简单文本格式）

    Args:
        y_true: 真实标签
        y_pred: 预测标签
        label_names: 标签名称列表
        task_name: 任务名称
    """
    print(f"\n{'='*60}")
    print(f"{task_name}混淆矩阵 (Confusion Matrix)")
    print(f"{'='*60}")

    cm = confusion_matrix(y_true, y_pred)

    # 打印表头
    header = "\\预测→"
    print(f"{header:>12}", end="")
    for name in label_names:
        print(f"{name:>8}", end="")
    print()

    # 打印每一行
    for i, row in enumerate(cm):
        print(f"{label_names[i]:>12}", end="")
        for val in row:
            print(f"{val:>8}", end="")
        print()


def evaluate():
    """主评估流程"""

    # 解析命令行参数
    checkpoint_name = sys.argv[1] if len(sys.argv) > 1 else "mtl_best"

    # 加载配置
    config = TrainingConfig()

    # 检查点路径
    checkpoint_dir = config.output_dir / checkpoint_name

    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"检查点目录不存在: {checkpoint_dir}")

    print(f"\n评估检查点: {checkpoint_dir}")
    print(f"{'='*60}\n")

    # 加载标签名称（使用本目录下的configs）
    label_maps_path = SCRIPT_DIR / "configs" / "label_maps.json"
    emotions, intents = load_label_names(label_maps_path)

    print(f"标签配置:")
    print(f"  情感类别 (3): {emotions}")
    print(f"  意图类别 (4): {intents}")
    print(f"  稀有状态ID: {config.rare_state_ids or '无'}")
    print()

    # 加载tokenizer（从检查点目录）
    tokenizer = BertTokenizer.from_pretrained(checkpoint_dir)
    print(f"已加载 tokenizer from {checkpoint_dir}")

    # 加载模型（关键：传入num_emotions和num_intents参数）
    model = MTLBertModel.from_pretrained(
        checkpoint_dir,
        num_emotions=config.num_emotions,
        num_intents=config.num_intents
    )
    print(f"已加载 model from {checkpoint_dir}")
    print(f"  情感类别数: {config.num_emotions}")
    print(f"  意图类别数: {config.num_intents}")

    # 设置设备和评估模式
    device = torch.device(config.device)
    model.to(device)
    model.eval()
    print(f"设备: {device}")
    print(f"模式: eval (no grad)")
    print()

    # 加载测试数据集
    test_dataset = MTLDataset(
        jsonl_path=str(config.data_dir / config.test_file),
        rare_state_ids=config.rare_state_ids
    )
    print(f"已加载测试集: {config.data_dir / config.test_file}")
    print(f"  样本数: {len(test_dataset)}")

    # 创建DataLoader
    collator = MTLDataCollator(tokenizer, config.max_seq_length)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=collator
    )
    print(f"批次大小: {config.batch_size}")
    print(f"批次数: {len(test_loader)}")
    print()

    # 推理收集
    all_emotion_preds = []
    all_emotion_labels = []
    all_intent_preds = []
    all_intent_labels = []

    print("开始推理...")
    print(f"{'='*60}\n")

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="评估进度", ncols=80):

            # 移动到设备
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            emotion_labels = batch["emotion_label"]
            intent_labels = batch["intent_label"]

            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            # 获取预测（argmax）
            emotion_logits = outputs["emotion_logits"]  # (B, num_emotions)
            intent_logits = outputs["intent_logits"]      # (B, num_intents)

            emotion_preds = torch.argmax(emotion_logits, dim=-1).cpu().numpy()
            intent_preds = torch.argmax(intent_logits, dim=-1).cpu().numpy()

            # 转换标签为numpy
            emotion_labels_np = emotion_labels.cpu().numpy()
            intent_labels_np = intent_labels.cpu().numpy()

            # 过滤-100掩码（只保留有效样本）
            emotion_mask = emotion_labels_np != -100
            intent_mask = intent_labels_np != -100

            # 收集有效样本
            all_emotion_preds.extend(emotion_preds[emotion_mask])
            all_emotion_labels.extend(emotion_labels_np[emotion_mask])

            all_intent_preds.extend(intent_preds[intent_mask])
            all_intent_labels.extend(intent_labels_np[intent_mask])

    print(f"\n推理完成！")
    print(f"有效样本数:")
    print(f"  情感任务: {len(all_emotion_labels)}")
    print(f"  意图任务: {len(all_intent_labels)}")
    print()

    # 转换为numpy数组用于sklearn
    all_emotion_preds = np.array(all_emotion_preds)
    all_emotion_labels = np.array(all_emotion_labels)
    all_intent_preds = np.array(all_intent_preds)
    all_intent_labels = np.array(all_intent_labels)

    # ========== 情感分类报告 ==========
    print_classification_report(
        all_emotion_labels,
        all_emotion_preds,
        emotions,
        "情感 (Emotion)"
    )

    # ========== 情感混淆矩阵 ==========
    print_confusion_matrix(
        all_emotion_labels,
        all_emotion_preds,
        emotions,
        "情感"
    )

    # ========== 意图分类报告 ==========
    print_classification_report(
        all_intent_labels,
        all_intent_preds,
        intents,
        "意图 (Intent)"
    )

    # ========== 意图混淆矩阵 ==========
    print_confusion_matrix(
        all_intent_labels,
        all_intent_preds,
        intents,
        "意图"
    )

    # 总结
    print(f"\n{'='*60}")
    print("评估完成！")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    evaluate()
