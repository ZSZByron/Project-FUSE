"""
Context management for M3 Cognitive Layer

Provides DialogTurn for single-turn data storage and DialogHistory for
multi-turn conversation tracking with sliding window.
Also provides ContextEnricher for enriching prob_dict with context information.
"""
from dataclasses import dataclass
from typing import List, Optional, Dict, Union, Any
from src.m3.models import ProbDict
from src.m3.config import M3Config
from src.m3.trend import detect_emotion_trend


@dataclass
class DialogTurn:
    """
    Single-turn conversation data container

    Stores complete information for one dialogue turn including text,
    emotion/intent classifications (coarse-grained), and probability
    distributions.
    """
    turn_id: int                           # Turn sequence number (starts from 1)
    text: str                              # User's original text
    emotion_id: Optional[int]              # Coarse emotion ID: 0=正面, 1=中性, 2=负面
    intent_id: Optional[int]               # Coarse intent ID: 0=投诉, 1=咨询, 2=建议, 3=表扬
    coarse_emotion: Optional[str]          # Coarse emotion: 正面/中性/负面
    coarse_intent: Optional[str]           # Coarse intent: 投诉/咨询/建议/表扬
    prob_dict: ProbDict                    # Probability distribution


class DialogHistory:
    """
    Multi-turn conversation history manager with sliding window

    Tracks dialogue turns up to max_length, automatically evicting oldest
    turns when the window is exceeded. Maintains total turn count including
    evicted turns for proper turn numbering.
    """

    def __init__(self, max_length: int = 10):
        """
        Initialize dialog history

        Args:
            max_length: Maximum number of turns to keep in sliding window
        """
        self.max_length = max_length
        self.turns: List[DialogTurn] = []
        self._total_turn_count: int = 0  # Track total turns including evicted

    def add_turn(self, turn: DialogTurn) -> None:
        """
        Add a turn to history, evicting oldest if exceeding max_length

        Args:
            turn: DialogTurn to add
        """
        self.turns.append(turn)
        self._total_turn_count += 1

        # Evict oldest if exceeding window size
        if len(self.turns) > self.max_length:
            self.turns.pop(0)

    def get_turn(self, turn_id: Optional[int] = None) -> Union[Optional[DialogTurn], List[DialogTurn]]:
        """
        Get a specific turn by ID, or all turns if turn_id is None

        Args:
            turn_id: Turn ID to retrieve. If None, returns all turns in window

        Returns:
            DialogTurn if found and turn_id specified, None if not found
            List[DialogTurn] if turn_id is None
        """
        if turn_id is None:
            return self.turns

        for turn in self.turns:
            if turn.turn_id == turn_id:
                return turn
        return None

    def get_recent_turns(self, count: int) -> List[DialogTurn]:
        """
        Get the most recent N turns

        Args:
            count: Number of recent turns to retrieve (capped by window size)

        Returns:
            List of most recent DialogTurn objects
        """
        # Cap count to available turns
        count = min(count, len(self.turns))
        return self.turns[-count:] if count > 0 else []

    def get_turn_count(self) -> int:
        """
        Get total number of turns (including evicted ones)

        Returns:
            Total turn count since session start
        """
        return self._total_turn_count

    def get_emotion_sequence(self) -> List[str]:
        """
        Get emotion sequence from all turns in window

        Returns:
            List of coarse emotion strings (e.g., ["正面", "负面", "负面"])
        """
        return [turn.coarse_emotion for turn in self.turns if turn.coarse_emotion]

    def get_emotion_trend(self) -> str:
        """
        Get emotion trend analysis result

        This is a placeholder for T3.5 (shared trend algorithm).
        Will be implemented in trend.py and called from here.

        Returns:
            Trend string: "first_turn", "stable", "escalating", "decreasing", "oscillating"
        """
        # Placeholder - T3.5 will implement the actual trend calculation
        # in src/m3/trend.py and this method will call it
        if self._total_turn_count == 0:
            return "first_turn"
        return "stable"  # Temporary placeholder

    def is_first_turn(self) -> bool:
        """
        Check if this is the first turn in the conversation

        Returns:
            True if no turns have been added yet
        """
        return self._total_turn_count == 0

    def clear(self) -> None:
        """Clear all turns from history"""
        self.turns.clear()
        self._total_turn_count = 0


class ContextEnricher:
    """
    Context enricher (Module 1) - Calls shared trend algorithm

    Enriches prob_dict with context information including emotion trend,
    risk flags, turn number, and emotion intensity.
    """

    def __init__(self, config: M3Config):
        """
        Initialize ContextEnricher with configuration

        Args:
            config: M3Config instance with cognitive layer settings
        """
        self.config = config

    def enrich(
        self,
        prob_dict: ProbDict,
        text: str,
        history: Optional[DialogHistory] = None
    ) -> Dict[str, Any]:
        """
        Enrich prob_dict with context information

        Adds fields to prob_dict without modifying existing emotion/intent structure:
        - emotion_trend: str (calls trend.py shared algorithm)
        - turn_number: int
        - context_available: bool
        - risk_flags: List[str]
        - emotion_intensity: float

        Args:
            prob_dict: Probability distribution from M1 model
            text: Current turn text (not used in current implementation but kept for future features)
            history: Optional DialogHistory for trend analysis

        Returns:
            Enriched prob_dict with additional context fields
        """
        # Create a copy to avoid modifying original (convert to regular dict)
        enriched: Dict[str, Any] = dict(prob_dict)

        # Call shared trend algorithm
        if history and history.get_turn_count() >= 2:
            emotion_sequence = history.get_emotion_sequence()
            trend_result = detect_emotion_trend(emotion_sequence)
            # Convert EmotionTrend enum to string value
            enriched["emotion_trend"] = trend_result.value if hasattr(trend_result, 'value') else trend_result
        else:
            enriched["emotion_trend"] = "first_turn"

        # Add other enrichment fields
        enriched["turn_number"] = history.get_turn_count() + 1 if history else 1
        enriched["context_available"] = history is not None

        # Generate risk flags
        enriched["risk_flags"] = self._generate_risk_flags(prob_dict, history)

        # Calculate emotion intensity
        enriched["emotion_intensity"] = self._calculate_intensity(prob_dict)

        return enriched

    def _generate_risk_flags(self, prob_dict: ProbDict, history: Optional[DialogHistory]) -> List[str]:
        """
        Generate risk flags based on prob_dict and history

        Args:
            prob_dict: Probability distribution
            history: Optional DialogHistory for context

        Returns:
            List of risk flag strings
        """
        flags = []

        # Check for escalating emotion trend
        if history and history.get_turn_count() >= 2:
            emotion_sequence = history.get_emotion_sequence()
            trend = detect_emotion_trend(emotion_sequence)
            trend_value = trend.value if hasattr(trend, 'value') else trend
            if trend_value == "escalating":
                flags.append("escalating_emotion")

        # Check for continuous negative emotions
        if history:
            recent = history.get_recent_turns(3)
            if recent and all(turn.coarse_emotion == "负面" for turn in recent):
                flags.append("continuous_negative")

        # Check for high intensity negative emotion
        negative_intensity = prob_dict.get("emotion", {}).get("负面", 0.0)
        if negative_intensity > 0.8:
            flags.append("high_intensity_negative")

        return flags

    def _calculate_intensity(self, prob_dict: ProbDict) -> float:
        """
        Calculate emotion intensity from prob_dict

        Args:
            prob_dict: Probability distribution

        Returns:
            Intensity value (0.0 to 1.0)
        """
        emotions = prob_dict.get("emotion", {})
        if not emotions:
            return 0.0

        # Return the maximum emotion probability as intensity
        return max(emotions.values())
