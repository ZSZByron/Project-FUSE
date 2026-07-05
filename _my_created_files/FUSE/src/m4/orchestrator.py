"""
M4 Pipeline Orchestrator - Main Orchestration Logic

Implements M4准则: 单进程内存闭环, M3黑盒调用, 管道扁平/API嵌套
Tasks 2 & 3 implementation: M4 config paths and M2 routing fix
"""
from pathlib import Path
from typing import Dict, Optional, Any
from src.m4.config import M4Config
from src.m4.predictor import Predictor
from src.m2.state_matcher import StateMatcher


class PipelineOrchestrator:
    """
    M4 Pipeline Orchestrator - coordinates perception, cognition, routing, and response.

    Follows M4 architecture准则:
    1. 感知层纯净: emotion_vector keeps None
    2. 管道扁平/API嵌套: Internal flat dict, API output nested
    3. 轻量可观测: Use pipeline_steps (no OpenTelemetry)
    4. 单进程内存闭环: workers=1, SessionManager TTL 30min
    5. M3黑盒调用: Only call M3.process(), don't modify M3 internals
    6. 接口占位/LLM代工: Mock/Real dual mode
    """

    def __init__(self, config: Optional[M4Config] = None):
        """
        Initialize orchestrator with configuration.

        Args:
            config: M4Config instance (default: load from m4_config.yaml)
        """
        if config is None:
            config = M4Config.from_yaml(
                str(Path(__file__).parent / "m4_config.yaml")
            )

        self.config = config

        # Lazy initialization - created when first accessed
        self._predictor: Optional[Predictor] = None
        self._state_matcher: Optional[StateMatcher] = None
        self._m3_pipeline: Optional[Any] = None  # M3 black box

        # Pipeline steps for lightweight observability (M4准则 #3)
        self.pipeline_steps = ["perception", "cognition", "routing", "response"]

    @property
    def predictor(self) -> Predictor:
        """Lazy-load M1 predictor."""
        if self._predictor is None:
            self._predictor = Predictor()
        return self._predictor

    @property
    def state_matcher(self) -> StateMatcher:
        """
        Lazy-load M2 StateMatcher with Task 3 routing fix.

        Task 3 Implementation: Pass explicit routing_config_path instead of
        relying on label_maps parent directory derivation.
        """
        if self._state_matcher is None:
            from pathlib import Path

            # Task 3 fix: Explicitly set M2 directory and routing_config_path
            m2_dir = Path(__file__).parent.parent / "m2"
            routing_config_path = str(m2_dir / "routing_config.yaml")

            self._state_matcher = StateMatcher(
                label_maps_path=self.config.label_maps_path,
                routing_config_path=routing_config_path  # Explicit path (Task 3 fix)
            )

        return self._state_matcher

    @property
    def m3_pipeline(self) -> Any:
        """
        Lazy-load M3 pipeline - M4准则 #5: M3黑盒调用.

        Only calls M3.process(), doesn't modify M3 internals.
        """
        if self._m3_pipeline is None:
            from src.m3.pipeline import M3Pipeline

            # M3 black box - we only call process(), don't modify internals
            self._m3_pipeline = M3Pipeline()

        return self._m3_pipeline

    def process(self, text: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Process input through complete M4 pipeline.

        Follows M4准则 #2: 管道扁平/API嵌套
        - Internal: Flat dict for processing
        - API output: Nested {perception, cognition, routing, response}

        Args:
            text: Input user text
            session_id: Optional session identifier

        Returns:
            Nested dict with pipeline results:
            {
                "perception": {...},  # M1 predictor output
                "cognition": {...},    # M3 pipeline output
                "routing": {...},      # M2 state matcher output
                "response": {...}     # M4 response generation
            }
        """
        # Step 1: Perception (M1)
        perception = self._run_perception(text)

        # Step 2: Cognition (M3) - M4准则 #5: M3黑盒调用
        cognition = self._run_cognition(text, perception)

        # Step 3: Routing (M2)
        routing = self._run_routing(perception, cognition)

        # Step 4: Response (M4)
        response = self._generate_response(perception, cognition, routing)

        # M4准则 #2: API output nested structure
        return {
            "perception": perception,
            "cognition": cognition,
            "routing": routing,
            "response": response
        }

    def _run_perception(self, text: str) -> Dict[str, Any]:
        """Run M1 perception layer."""
        prediction = self.predictor.predict(text)

        # M4准则 #1: 感知层纯净 - emotion_vector keeps None
        # We don't forge continuous vectors, keep discrete predictions
        return {
            "text": text,
            "emotion_id": prediction["emotion_id"],
            "intent_id": prediction["intent_id"],
            "emotion_label": prediction["emotion_label"],
            "intent_label": prediction["intent_label"],
            "emotion_probs": prediction["emotion_probs"],
            "intent_probs": prediction["intent_probs"],
            "confidence": prediction["confidence"],
            "emotion_vector": None  # M4准则 #1: No continuous vector forgery
        }

    def _run_cognition(self, text: str, perception: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run M3 cognition layer - M4准则 #5: M3黑盒调用.

        Only calls M3.process(), doesn't understand or modify M3 internals.
        """
        # M3 black box - we only call the interface
        m3_result = self.m3_pipeline.process(text, perception)

        return {
            "context": m3_result.get("context", {}),
            "analysis": m3_result.get("analysis", {}),
            "recommendations": m3_result.get("recommendations", [])
        }

    def _run_routing(self, perception: Dict[str, Any], cognition: Dict[str, Any]) -> Dict[str, Any]:
        """Run M2 routing layer with StateMatcher."""
        # Build probability dict for StateMatcher
        prob_dict = {
            "emotion": perception["emotion_probs"],
            "intent": perception["intent_probs"]
        }

        # Get routing decision from M2
        routing_result = self.state_matcher.route(prob_dict)

        return {
            "route": routing_result.get("route", "standard"),
            "confidence": routing_result.get("confidence", 0.0),
            "action": routing_result.get("action", "process"),
            "rule_bindings": routing_result.get("rule_bindings", [])
        }

    def _generate_response(
        self,
        perception: Dict[str, Any],
        cognition: Dict[str, Any],
        routing: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate M4 response based on all previous layers."""
        # M4准则 #6: 接口占位/LLM代工 - Mock implementation for now
        return {
            "status": "success",
            "message": "Response generated (mock implementation)",
            "recommendations": cognition.get("recommendations", []),
            "next_action": routing.get("action", "process")
        }