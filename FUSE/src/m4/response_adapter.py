"""
Response Adapter — transforms flat orchestrator dict to nested API response.

准则2: 管道扁平/API嵌套 — the orchestrator works with a flat dict internally,
but the API presents a 4-layer nested structure (perception/cognition/routing/response).
"""
from typing import Any, Dict


class ResponseAdapter:
    """Transforms internal flat dict to nested API response (准则2: 管道扁平/API嵌套)."""

    @staticmethod
    def to_nested(raw_response: Dict[str, Any]) -> Dict[str, Any]:
        """Convert flat orchestrator response to 4-layer nested structure.

        Layers: perception / cognition / routing / response

        Args:
            raw_response: Flat dict returned by PipelineOrchestrator.analyze()

        Returns:
            Nested dict matching NestedAPIResponse TypedDict schema
        """
        prob_dict = raw_response.get("prob_dict", {})
        enriched = raw_response.get("enriched_prob_dict", {})

        return {
            "perception": {
                "emotion": prob_dict.get("emotion", {}),
                "intent": prob_dict.get("intent", {}),
                "emotion_vector": raw_response.get("emotion_vector"),  # None (准则1)
            },
            "cognition": {
                "emotion_trend": enriched.get("emotion_trend", "unknown"),
                "emotion_intensity": enriched.get("emotion_intensity", 0.0),
                "risk_flags": enriched.get("risk_flags", []),
                "intent_sub": enriched.get("intent_sub", []),
                "context_available": enriched.get("context_available", False),
                "turn_number": enriched.get("turn_number", 0),
            },
            "routing": {
                "route": raw_response.get("route"),
                "rule_id": raw_response.get("rule_id"),
                "rule_desc": raw_response.get("rule_desc"),
                "route_confidence": raw_response.get("route_confidence"),
            },
            "response": {
                "llm_response": raw_response.get("llm_response"),
                "guard_passed": raw_response.get("guard_passed", True),
                "guard_reason": raw_response.get("guard_reason", ""),
            },
            "pipeline_steps": raw_response.get("pipeline_steps", []),
            "processing_time_ms": raw_response.get("processing_time_ms", 0),
            "session_id": raw_response.get("session_id"),
        }
