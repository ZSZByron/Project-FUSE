"""
Analyzers re-export layer (thin wrapper)

Re-exports Module 2 analyzers for convenient importing.
"""
from .intent_decomposer import IntentDecomposer
from .emotion_trend_analyzer import EmotionTrendAnalyzer

__all__ = ["IntentDecomposer", "EmotionTrendAnalyzer"]