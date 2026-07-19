"""
CognitivePipeline - M3 Cognitive Layer Integration

Orchestrates ContextEnricher, IntentDecomposer, and EmotionTrendAnalyzer
into a unified processing pipeline.

v3 key features:
- Exception degradation contract: copy.copy(prob_dict) + contract field injection
- m1_output=None reverse lookup: uses label_maps dict (not list.index)
- Non-destructive: does not modify emotion/intent fields
- M2 compatibility: output consumed by StateMatcher
"""
import logging
import asyncio
from typing import Dict, Any, Optional, List

from src.m3.config import M3Config
from src.m3.context import DialogTurn, DialogHistory, ContextEnricher
from src.m3.analyzers import IntentDecomposer, EmotionTrendAnalyzer
from src.m3.models import ProbDict

logger = logging.getLogger(__name__)


class CognitivePipeline:
    """M3 cognitive layer unified orchestration entry point

    Non-thread-safe. Instance lifecycle = single request.
    Manages per-session DialogHistory for multi-turn enrichment.
    """

    def __init__(self, config: M3Config):
        """Initialize all cognitive modules

        Args:
            config: M3Config with label mappings and module settings
        """
        self.config = config
        self.context_enricher = ContextEnricher(config)
        self.intent_decomposer = IntentDecomposer(config)
        self.emotion_trend_analyzer = EmotionTrendAnalyzer(config)
        self.histories: Dict[str, DialogHistory] = {}

    async def process(
        self,
        prob_dict: ProbDict,
        text: str,
        session_id: str,
        m1_output: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """Process prob_dict with full enrichment pipeline

        Complete data flow:
        1. Get/create DialogHistory (per session_id)
        2. Build DialogTurn (with m1_output=None reverse lookup)
        3. ContextEnricher.enrich() for base enrichment
        4. Parallel call IntentDecomposer + EmotionTrendAnalyzer
        5. Merge results, add enrichment fields

        v3 key features:
        1. Exception degradation: copy.copy(prob_dict) + contract field injection
        2. m1_output=None reverse lookup: uses label_maps dict
        3. Non-destructive: does not modify emotion/intent fields

        Args:
            prob_dict: Coarse-grained probability dict from M1
            text: User's input text
            session_id: Session identifier for history management
            m1_output: Optional M1 model output with logits (for direct argmax)

        Returns:
            Enriched dict with context fields, or fallback copy on exception
        """
        history: Optional[DialogHistory] = None
        try:
            # Get or create history for this session
            history = self.histories.get(session_id)
            if history is None:
                history = DialogHistory(max_length=self.config.window_size)
                self.histories[session_id] = history

            # Base enrichment (ContextEnricher) - BEFORE adding turn to history
            # so turn_number is calculated correctly (current count + 1)
            enriched = self.context_enricher.enrich(prob_dict, text, history)

            # Build DialogTurn (includes m1_output=None reverse lookup)
            turn = self._build_dialog_turn(prob_dict, text, m1_output, history)
            history.add_turn(turn)

            # Determine top intent for IntentDecomposer
            intent_dict = dict(prob_dict["intent"])
            top_intent = max(intent_dict, key=intent_dict.get)  # type: ignore[arg-type]

            # Parallel LLM analysis calls
            if self.config.enable_intent_decomposition:
                trend_result, intent_sub = await asyncio.gather(
                    self.emotion_trend_analyzer.analyze(
                        text, history.get_emotion_sequence()
                    ),
                    self.intent_decomposer.decompose(
                        text, top_intent, prob_dict
                    )
                )
            else:
                trend_result = await self.emotion_trend_analyzer.analyze(
                    text, history.get_emotion_sequence()
                )
                intent_sub: List[Dict[str, Any]] = []

            # Merge results into enriched dict
            enriched["intent_sub"] = intent_sub
            enriched["trend_analysis"] = trend_result
            enriched["m3_version"] = "1.0"

            return enriched

        except Exception as e:
            # v3 key: exception degradation contract
            logger.warning(
                f"CognitivePipeline exception: {e}", exc_info=True
            )
            # Shallow copy and cast to mutable dict for contract field injection
            fallback: Dict[str, Any] = dict(prob_dict)
            fallback["context_available"] = False
            fallback["turn_number"] = history.get_turn_count() if history else 1
            fallback["risk_flags"] = []
            return fallback

    def _build_dialog_turn(
        self,
        prob_dict: ProbDict,
        text: str,
        m1_output: Optional[Dict],
        history: DialogHistory
    ) -> DialogTurn:
        """Build DialogTurn with m1_output=None reverse lookup

        When m1_output is provided, uses argmax on logits directly.
        When m1_output is None, reverse-lookups IDs from prob_dict using
        coarse_emotion2id / coarse_intent2id dicts (NOT list.index).

        Args:
            prob_dict: Coarse-grained probability distribution
            text: User's input text
            m1_output: Optional M1 model output with emotion/intent logits
            history: DialogHistory for turn numbering

        Returns:
            DialogTurn with resolved emotion/intent IDs and labels
        """
        if m1_output is not None:
            # Direct argmax from M1 logits
            import torch
            emotion_id = int(m1_output["emotion_logits"].argmax().item())
            intent_id = int(m1_output["intent_logits"].argmax().item())
            # Config attrs guaranteed non-None by __post_init__
            assert self.config.coarse_emotion_list is not None
            assert self.config.coarse_intent_list is not None
            coarse_emotion = self.config.coarse_emotion_list[emotion_id]
            coarse_intent = self.config.coarse_intent_list[intent_id]
        else:
            # v3 key: reverse lookup using dict (not list.index)
            emotion_dict = dict(prob_dict["emotion"])
            intent_dict = dict(prob_dict["intent"])
            top_emotion = max(emotion_dict, key=emotion_dict.get)  # type: ignore[arg-type]
            top_intent = max(intent_dict, key=intent_dict.get)  # type: ignore[arg-type]
            assert self.config.coarse_emotion2id is not None
            assert self.config.coarse_intent2id is not None
            emotion_id = self.config.coarse_emotion2id[top_emotion]
            intent_id = self.config.coarse_intent2id[top_intent]
            coarse_emotion = top_emotion
            coarse_intent = top_intent

        return DialogTurn(
            turn_id=history.get_turn_count() + 1,
            text=text,
            emotion_id=emotion_id,
            intent_id=intent_id,
            coarse_emotion=coarse_emotion,
            coarse_intent=coarse_intent,
            prob_dict=prob_dict
        )
