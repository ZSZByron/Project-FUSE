"""
M3 Cognitive Layer - Complete module exports

This module provides:
- ProbDict: Type definition for probability dictionaries (emotion/intent)
- SubIntent: Type definition for decomposed intent components
- M3Config: Configuration dataclass for cognitive layer settings
- DialogTurn, DialogHistory: Context management (Module 1)
- ContextEnricher: Context enrichment (Module 1)
- detect_emotion_trend: Shared emotion trend algorithm
- IntentDecomposer: Intent decomposition (Module 2)
- EmotionTrendAnalyzer: Emotion trend analysis (Module 2)
"""

# Types
from .models import ProbDict, SubIntent

# Config
from .config import M3Config

# Context (Module 1)
from .context import DialogTurn, DialogHistory, ContextEnricher

# Trend (shared algorithm)
from .trend import detect_emotion_trend, EmotionTrend

# Analyzers (Module 2)
from .analyzers import IntentDecomposer, EmotionTrendAnalyzer

# Pipeline (T8)
from .pipeline import CognitivePipeline

__all__ = [
    "ProbDict", "SubIntent",
    "M3Config",
    "DialogTurn", "DialogHistory", "ContextEnricher",
    "detect_emotion_trend", "EmotionTrend",
    "IntentDecomposer", "EmotionTrendAnalyzer",
    "CognitivePipeline",
]
