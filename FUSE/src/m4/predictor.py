"""
M4 Predictor - 感知层预测封装

准则6: 接口占位/LLM代工
- Mock 模式：基于关键词的概率模拟（当前默认）
- Real 模式：加载 M1 MTLBertModel 权重进行推理（需 model_weights_path 存在）
"""

import os
import json
import random
import asyncio
from typing import Dict, Optional
from pathlib import Path


class MTLPredictor:
    """
    多任务学习预测器，封装 M1 感知模型。

    双模式运行:
        - Mock: 基于关键词的概率模拟，无需模型权重
        - Real: 加载 MTLBertModel checkpoint 进行推理

    输出 prob_dict 契约 (粗粒度):
        {
            "emotion": {"正面": float, "中性": float, "负面": float},   # sum=1.0
            "intent":  {"投诉": float, "咨询": float, "建议": float, "表扬": float}  # sum=1.0
        }
    """

    # --- 关键词规则 (Mock 模式用) ---

    _INTENT_KEYWORDS: Dict[str, list] = {
        "投诉": ["差", "烂", "垃圾", "投诉", "退款", "不满", "失望", "气死", "骗"],
        "咨询": ["怎么", "如何", "哪里", "什么时候", "问", "请问", "咨询", "了解"],
        "建议": ["建议", "希望", "应该", "可以", "改进", "优化"],
        "表扬": ["好", "棒", "不错", "赞", "满意", "喜欢", "谢谢"],
    }

    _EMOTION_KEYWORDS: Dict[str, list] = {
        "负面": ["差", "烂", "垃圾", "不满", "失望", "气死", "骗", "难看", "糟糕"],
        "正面": ["好", "棒", "不错", "赞", "满意", "喜欢"],
    }

    def __init__(self, config) -> None:
        """
        初始化预测器。

        Args:
            config: M4Config 实例，需提供 model_weights_path、
                    coarse_emotion_labels、coarse_intent_labels 等属性。
        """
        self.config = config
        self.mock_mode: bool = True
        self.model = None

        # 从 config 读取标签名，若不可用则使用 label_maps.json 默认值
        self._emotion_labels = getattr(
            config, "coarse_emotion_labels", ["正面", "中性", "负面"]
        )
        self._intent_labels = getattr(
            config, "coarse_intent_labels", ["投诉", "咨询", "建议", "表扬"]
        )

        # 尝试加载真实模型权重（仅当 mock_mode=false 时）
        mock_mode = getattr(config, "mock_mode", True)
        weights_path = getattr(config, "model_weights_path", None)
        if not mock_mode and weights_path and os.path.exists(weights_path):
            self.model = self._load_real_model(weights_path)
            self.mock_mode = False

    async def predict(self, text: str) -> Dict[str, Dict[str, float]]:
        """
        对输入文本进行情感+意图联合预测。

        Args:
            text: 用户输入文本

        Returns:
            prob_dict，包含 "emotion" 和 "intent" 两个子字典，
            键为粗粒度中文标签，值为概率（各子字典之和为 1.0）。
        """
        if self.mock_mode:
            return self._mock_predict(text)
        return await asyncio.to_thread(self._real_predict, text)

    # ================================================================
    # Mock 模式
    # ================================================================

    def _mock_predict(self, text: str) -> Dict[str, Dict[str, float]]:
        """
        基于关键词的 Mock 预测。

        算法:
            1. 扫描文本，匹配各关键词类别
            2. 基础概率 0.15/类，匹配类 +0.5
            3. 添加 ±0.05 随机扰动
            4. 归一化到 sum=1.0
        """
        return {
            "emotion": self._keyword_score(text, self._EMOTION_KEYWORDS, self._emotion_labels),
            "intent": self._keyword_score(text, self._INTENT_KEYWORDS, self._intent_labels),
        }

    def _keyword_score(
        self,
        text: str,
        keyword_map: Dict[str, list],
        label_names: list,
    ) -> Dict[str, float]:
        """
        通用关键词评分+归一化。

        Args:
            text: 输入文本
            keyword_map: {标签: [关键词列表]}
            label_names: 输出的标签名列表（决定输出顺序和默认值）

        Returns:
            {标签名: 概率}，sum=1.0
        """
        base_prob = 0.15
        match_boost = 0.5
        perturbation_range = 0.05

        scores: Dict[str, float] = {}
        for label in label_names:
            scores[label] = base_prob

        # 对匹配的关键词类别加分
        for label, keywords in keyword_map.items():
            if label in scores and any(kw in text for kw in keywords):
                scores[label] += match_boost

        # 随机扰动
        for label in scores:
            scores[label] += random.uniform(-perturbation_range, perturbation_range)

        # 归一化
        return self._normalize(scores)

    @staticmethod
    def _normalize(scores: Dict[str, float]) -> Dict[str, float]:
        """将概率字典归一化，确保 sum=1.0。"""
        total = sum(scores.values())
        if total <= 0:
            # 极端情况：全为 0 或负数，回退到均匀分布
            n = len(scores)
            return {k: round(1.0 / n, 4) for k in scores}
        return {k: round(v / total, 4) for k, v in scores.items()}

    # ================================================================
    # Real 模式（占位，当前不可达）
    # ================================================================

    def _load_real_model(self, weights_path: str):
        """
        从权重文件加载 M1 MTLBertModel。

        支持两种格式：
            - safetensors (.safetensors): 使用 safetensors.torch.load_file()
            - torch pickle (.pt/.pth): 使用 torch.load()

        仅在 weights_path 存在时执行，因此 Mock 模式不需要 torch/transformers。
        """
        import torch
        from transformers import BertTokenizer, BertConfig

        # 确定 BERT 预训练模型名
        bert_name = getattr(self.config, "bert_model_name", "bert-base-chinese")

        # 加载 tokenizer
        tokenizer = BertTokenizer.from_pretrained(bert_name)

        # 根据文件格式选择加载方式
        if weights_path.endswith(".safetensors"):
            from safetensors.torch import load_file
            model_state = load_file(weights_path)
            model_config = None
        else:
            # torch pickle 格式（.pt / .pth）
            checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model_state = checkpoint["model_state_dict"]
                model_config = checkpoint.get("config", None)
            else:
                model_state = checkpoint
                model_config = None

        # 构建 BERT config
        if model_config is not None:
            bert_config = BertConfig.from_dict(model_config) if isinstance(model_config, dict) else model_config
        else:
            bert_config = BertConfig.from_pretrained(bert_name)

        # 延迟导入 M1 模型类，避免 Mock 模式下的依赖
        from src.m1.model import MTLBertModel

        num_emotions = getattr(self.config, "num_emotions", 3)
        num_intents = getattr(self.config, "num_intents", 4)

        model = MTLBertModel(bert_config, num_emotions=num_emotions, num_intents=num_intents)
        model.load_state_dict(model_state, strict=False)
        model.eval()

        return {
            "tokenizer": tokenizer,
            "model": model,
            "max_seq_length": getattr(self.config, "max_seq_length", 128),
        }

    def _real_predict(self, text: str) -> Dict[str, Dict[str, float]]:
        """
        真实模型推理。当前不可达（无 weights 文件）。

        使用 softmax 将 logits 转为概率，映射到粗粒度标签名。
        """
        import torch

        assert self.model is not None, "Real mode requires loaded model"

        tokenizer = self.model["tokenizer"]
        model = self.model["model"]
        max_len = self.model["max_seq_length"]

        inputs = tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            emotion_probs = torch.softmax(outputs["emotion_logits"], dim=-1).squeeze(0)
            intent_probs = torch.softmax(outputs["intent_logits"], dim=-1).squeeze(0)

        # 将概率映射到粗粒度标签名
        emotion_dict = {
            self._emotion_labels[i]: round(float(emotion_probs[i]), 4)
            for i in range(min(len(self._emotion_labels), len(emotion_probs)))
        }
        intent_dict = {
            self._intent_labels[i]: round(float(intent_probs[i]), 4)
            for i in range(min(len(self._intent_labels), len(intent_probs)))
        }

        return {"emotion": emotion_dict, "intent": intent_dict}
