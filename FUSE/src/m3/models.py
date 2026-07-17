"""
Type definitions for M3 Cognitive Layer

Defines TypedDict structures for probability distributions and intent analysis.
"""
from typing import TypedDict, List, Dict


class SubIntent(TypedDict):
    """
    Decomposed sub-intent component from compound intent analysis.

    Attributes:
        intent: Coarse-grained intent name (投诉/咨询/建议/表扬)
        target: Target object of the intent (e.g., "服务质量", "配送问题")
        confidence: Confidence score 0-1 for this sub-intent
    """
    intent: str          # 意图名称 (粗粒度: 投诉/咨询/建议/表扬)
    target: str          # 意图对象 (如 "服务质量", "配送问题")
    confidence: float    # 置信度 0-1


class ProbDict(TypedDict):
    """
    Probability dictionary for coarse-grained emotion and intent predictions.

    This contains the raw probability distributions from M1 model output,
    restricted to coarse-grained categories only.

    Attributes:
        emotion: Dict mapping coarse emotions to probabilities
                 Keys: "正面", "中性", "负面"
                 Values: float 0-1, sum to 1.0
        intent: Dict mapping coarse intents to probabilities
                Keys: "投诉", "咨询", "建议", "表扬"
                Values: float 0-1, sum to 1.0
    """
    emotion: Dict[str, float]      # 粗粒度: {"正面": 0.10, "中性": 0.15, "负面": 0.75}
    intent: Dict[str, float]       # 粗粒度: {"投诉": 0.75, "咨询": 0.10, "建议": 0.10, "表扬": 0.05}
