"""
Emotion trend detection algorithm (shared by T4 and T6)

Provides trend detection logic for emotion sequence analysis.
Used by both ContextEnricher (T4) and EmotionTrendAnalyzer (T6).
"""
from typing import List
from enum import Enum


class EmotionTrend(str, Enum):
    """
    Emotion trend enumeration

    String-based enum for compatibility with dict keys and JSON serialization.
    All values are lowercase strings with underscores.
    """
    FIRST_TURN = "first_turn"
    STABLE = "stable"
    ESCALATING = "escalating"
    DECREASING = "decreasing"
    OSCILLATING = "oscillating"


def detect_emotion_trend(emotion_sequence: List[str]) -> EmotionTrend:
    """
    Detect emotion trend from sequence (shared algorithm for T4/T6)

    Algorithm rules (from plan specification):
    1. len < 2 → first_turn
    2. All same → stable
    3. Positive-negative alternation ≥ 2 times → oscillating
    4. Latest is negative AND previous negative rate < 1.0 → escalating
    5. Latest is positive/neutral AND has negative history → decreasing
    6. Other → stable

    Args:
        emotion_sequence: Coarse-grained emotion sequence (正面/中性/负面),
                         ordered from oldest to newest

    Returns:
        EmotionTrend enum value (string-compatible)

    Examples:
        >>> detect_emotion_trend([])
        EmotionTrend.FIRST_TURN
        >>> detect_emotion_trend(["正面", "正面", "正面"])
        EmotionTrend.STABLE
        >>> detect_emotion_trend(["中性", "负面", "负面"])
        EmotionTrend.ESCALATING
        >>> detect_emotion_trend(["负面", "正面", "负面", "正面"])
        EmotionTrend.OSCILLATING
    """
    # Rule 1: Empty or single element
    if len(emotion_sequence) < 2:
        return EmotionTrend.FIRST_TURN

    # Rule 2: All emotions are the same
    if len(set(emotion_sequence)) == 1:
        return EmotionTrend.STABLE

    # Rule 3: Positive-negative alternation detection (oscillation)
    # Count switches between positive and negative (ignoring neutral)
    switches = sum(
        1 for i in range(1, len(emotion_sequence))
        if {emotion_sequence[i-1], emotion_sequence[i]} == {"正面", "负面"}
    )

    # Oscillation when switches >= 2 AND the last 2 are still alternating
    # (meaning the pattern hasn't settled into a trend)
    if switches >= 2:
        # Check if last 2 are different (still alternating)
        if len(emotion_sequence) >= 2:
            last_pair = {emotion_sequence[-2], emotion_sequence[-1]}
            # If last 2 are positive-negative, still oscillating
            if last_pair == {"正面", "负面"}:
                return EmotionTrend.OSCILLATING

    # Rule 4: Escalating detection (latest is negative, not all previous were negative)
    if emotion_sequence[-1] == "负面":
        # Calculate negative ratio in all but latest emotion
        previous_count = len(emotion_sequence) - 1
        if previous_count > 0:
            negative_count = sum(1 for e in emotion_sequence[:-1] if e == "负面")
            negative_ratio = negative_count / previous_count
            if negative_ratio < 1.0:
                return EmotionTrend.ESCALATING

    # Rule 5: Decreasing detection (latest is positive/neutral with negative history)
    if emotion_sequence[-1] in ("正面", "中性"):
        negative_count = sum(1 for e in emotion_sequence if e == "负面")
        if negative_count > 0:
            return EmotionTrend.DECREASING

    # Rule 6: Default to stable
    return EmotionTrend.STABLE
