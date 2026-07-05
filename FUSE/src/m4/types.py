"""
Type definitions for M4 Orchestration Layer

Defines request/response models and internal data structures for the
M4 API layer that connects M1 (perception), M2 (routing), M3 (cognition).
"""
from typing import Any, Dict, List, Optional, TypedDict, Union

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Incoming request (Pydantic BaseModel for FastAPI validation)
# ---------------------------------------------------------------------------

class AnalyzeRequest(BaseModel):
    """Incoming analysis request from client."""
    text: str
    session_id: str
    request_id: Optional[str] = None  # auto-uuid if None


# ---------------------------------------------------------------------------
# Full pipeline response (returned to client)
# ---------------------------------------------------------------------------

class AnalyzeResponse(TypedDict):
    """Full pipeline response returned to the client."""
    text: str
    prob_dict: Dict[str, Dict[str, float]]
    enriched_prob_dict: Dict[str, Any]
    route: str
    rule_id: int
    rule_desc: str
    llm_response: str
    pipeline_steps: List[Dict[str, Any]]
    processing_time_ms: float
    degraded: Optional[bool]
    emotion_vector: Optional[List[float]]  # Always None (准则1)
    route_confidence: Optional[float]
    tokens_consumed: Optional[Dict[str, int]]
    guard_passed: Optional[bool]
    guard_reason: Optional[str]
    session_id: str


# ---------------------------------------------------------------------------
# Nested response sub-structures
# ---------------------------------------------------------------------------

class NestedPerception(TypedDict):
    """M1 perception output: emotion and intent probability distributions."""
    emotion: Dict[str, float]
    intent: Dict[str, float]
    emotion_vector: Optional[List[float]]


class NestedCognition(TypedDict):
    """M3 cognitive output: trend analysis, risk flags, intent decomposition."""
    emotion_trend: str
    emotion_intensity: float
    risk_flags: List[str]
    intent_sub: List[Dict[str, Any]]
    context_available: bool
    turn_number: int


class NestedRouting(TypedDict):
    """M2 routing output: matched route rule and confidence."""
    route: str
    rule_id: int
    rule_desc: str
    route_confidence: Optional[float]


class NestedResponseData(TypedDict):
    """LLM response output: generated reply and guard results."""
    llm_response: str
    guard_passed: bool
    guard_reason: str


class NestedAPIResponse(TypedDict):
    """Structured response with all pipeline stages nested."""
    perception: NestedPerception
    cognition: NestedCognition
    routing: NestedRouting
    response: NestedResponseData
    pipeline_steps: List[Dict[str, Any]]
    processing_time_ms: float
    session_id: str


# ---------------------------------------------------------------------------
# Guard / degradation responses
# ---------------------------------------------------------------------------

class BlockedResponse(TypedDict):
    """Response when input is blocked by guard rules."""
    blocked: bool
    reason: str
    original_text: str  # 截取前10字 + "***"


class DegradedResponse(TypedDict):
    """Response when pipeline is in degraded/mock mode."""
    degraded: bool
    reason: str
    prob_dict: Optional[Dict[str, Dict[str, float]]]
    fallback_response: str


# ---------------------------------------------------------------------------
# Union type for all possible responses
# ---------------------------------------------------------------------------

M4Response = Union[NestedAPIResponse, BlockedResponse, DegradedResponse]
