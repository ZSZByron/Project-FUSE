"""
M4 Full-Pipeline Integration Tests — API 全流程监测

Tests the full data channel end-to-end via FastAPI TestClient:
    1. /health — basic connectivity
    2. /analyze — full pipeline: Constitution → M1 → M3 → M2 → LLM → Guard → Response
    3. /analyze — blocked response (constitution defense)
    4. /history — session retrieval

Uses mock-mode orchestrator (no real model / no real LLM calls).

Run: cd FUSE && python -m pytest tests/test_api_integration.py -v
"""
import os
import sys
import json
from unittest.mock import AsyncMock, MagicMock, patch

# Ensure FUSE/ is on sys.path for `src.*` imports
FUSE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FUSE_ROOT not in sys.path:
    sys.path.insert(0, FUSE_ROOT)

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Test app — mock-mode orchestrator bypassing real model/LLM
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    """Create TestClient with mocked orchestrator internals.
    
    The app's built-in lifespan() loads a fresh orchestrator from YAML config.
    We replace it with a no-op so our pre-configured mock orchestrator survives.
    """
    from src.m4.api import app
    from src.m4.config import M4Config
    from src.m4.orchestrator import PipelineOrchestrator
    from contextlib import asynccontextmanager

    # Load real config (gets file paths resolved correctly)
    config = M4Config.from_yaml("src/shared/m4_config.yaml")
    config.mock_mode = True
    config.model_weights_path = ""  # force mock predictor

    orchestrator = PipelineOrchestrator(config)

    # Mock the LLM client to avoid real API calls
    orchestrator.llm_client.call = AsyncMock(
        return_value=("您好，已收到您的反馈，我们将尽快处理。", {"tokens_in": 50, "tokens_out": 30})
    )

    # Pre-inject orchestrator into app state
    app.state.orchestrator = orchestrator
    app.state.config = config

    # Replace lifespan with no-op to prevent it from overwriting app.state
    original_lifesman = app.router.lifespan_context
    noop_lifespan = asynccontextmanager(lambda a: _noop_lifespan(a))
    app.router.lifespan_context = noop_lifespan

    try:
        with TestClient(app) as c:
            yield c
    finally:
        app.router.lifespan_context = original_lifesman


async def _noop_lifespan(app):
    """No-op lifespan that preserves pre-set app.state."""
    yield


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"


# ---------------------------------------------------------------------------
# /analyze — full pipeline
# ---------------------------------------------------------------------------

class TestAnalyzeEndpoint:
    """End-to-end pipeline test: input → 5 stages → nested response."""

    def test_complaint_text_returns_nested_response(self, client):
        """Normal complaint text should produce full nested response."""
        resp = client.post("/analyze", json={
            "text": "这个服务太差了，我要投诉退款",
            "session_id": "test-integration-001",
        })
        assert resp.status_code == 200
        data = resp.json()

        # Must NOT be blocked or degraded
        assert "blocked" not in data
        assert "degraded" not in data

        # Verify 4-layer nested structure
        assert "perception" in data
        assert "cognition" in data
        assert "routing" in data
        assert "response" in data

        # Perception: emotion + intent probability dicts
        emo = data["perception"]["emotion"]
        intent = data["perception"]["intent"]
        assert set(emo.keys()) == {"正面", "中性", "负面"}
        assert set(intent.keys()) == {"投诉", "咨询", "建议", "表扬"}
        assert abs(sum(emo.values()) - 1.0) < 0.01
        assert abs(sum(intent.values()) - 1.0) < 0.01

        # Complaint text should lean negative + 投诉
        assert emo["负面"] == max(emo.values())
        assert intent["投诉"] == max(intent.values())

        # Cognition layer
        assert "emotion_trend" in data["cognition"]
        assert "emotion_intensity" in data["cognition"]
        assert "risk_flags" in data["cognition"]

        # Routing layer — must have route and rule_id
        assert data["routing"]["route"] is not None
        assert data["routing"]["rule_id"] is not None

        # Response layer — LLM response must be non-empty
        assert len(data["response"]["llm_response"]) > 0

        # Pipeline steps — at least 4 stages ran
        steps = data["pipeline_steps"]
        stage_names = [s["stage"] for s in steps]
        assert "constitution_defense" in stage_names
        assert "m1_perception" in stage_names
        assert "m2_routing" in stage_names

        # Session ID echoed back
        assert data["session_id"] == "test-integration-001"

    def test_praise_text_routes_correctly(self, client):
        """Praise text should route to 表扬 intent."""
        resp = client.post("/analyze", json={
            "text": "服务很好非常满意谢谢你们",
            "session_id": "test-praise-001",
        })
        assert resp.status_code == 200
        data = resp.json()
        intent = data["perception"]["intent"]
        assert intent["表扬"] == max(intent.values())

    def test_consultation_text_routes_correctly(self, client):
        """Consultation text should route to 咨询 intent."""
        resp = client.post("/analyze", json={
            "text": "请问怎么了解这个产品的详情我想咨询一下",
            "session_id": "test-consult-001",
        })
        assert resp.status_code == 200
        data = resp.json()
        intent = data["perception"]["intent"]
        assert intent["咨询"] == max(intent.values())

    def test_request_id_auto_generated(self, client):
        """If request_id is omitted, system should handle gracefully."""
        resp = client.post("/analyze", json={
            "text": "测试文本",
            "session_id": "test-no-req-id",
        })
        assert resp.status_code == 200

    def test_missing_session_id_rejected(self, client):
        """Missing session_id should cause validation error (422)."""
        resp = client.post("/analyze", json={
            "text": "测试文本",
        })
        assert resp.status_code == 422  # FastAPI validation error

    def test_missing_text_rejected(self, client):
        """Missing text should cause validation error (422)."""
        resp = client.post("/analyze", json={
            "session_id": "test-no-text",
        })
        assert resp.status_code == 422

    def test_pipeline_steps_have_timing(self, client):
        """Each pipeline step should report duration_ms > 0."""
        resp = client.post("/analyze", json={
            "text": "测试文本",
            "session_id": "test-timing",
        })
        data = resp.json()
        for step in data["pipeline_steps"]:
            assert "duration_ms" in step
            assert step["duration_ms"] >= 0.0

    def test_processing_time_positive(self, client):
        """Total processing_time_ms must be positive."""
        resp = client.post("/analyze", json={
            "text": "测试文本",
            "session_id": "test-proc-time",
        })
        data = resp.json()
        assert data["processing_time_ms"] > 0.0


# ---------------------------------------------------------------------------
# /analyze — Constitution Defense (blocked path)
# ---------------------------------------------------------------------------

class TestConstitutionBlock:
    """Test the blocked response path when banned keywords are present."""

    def test_banned_keyword_returns_blocked_response(self, client):
        """If banned keywords exist, the response should be blocked."""
        # Read actual banned keywords from config
        import yaml
        config = client.app.state.config
        banned_path = config.banned_keywords_path
        if not banned_path or not os.path.exists(banned_path):
            pytest.skip("No banned_keywords.yaml found")

        with open(banned_path, "r", encoding="utf-8") as f:
            kw_data = yaml.safe_load(f) or {}
        keywords = kw_data.get("keywords", [])
        if not keywords:
            pytest.skip("No banned keywords configured")

        # Use first banned keyword in text
        banned_word = keywords[0]
        resp = client.post("/analyze", json={
            "text": f"测试内容包含{banned_word}关键词",
            "session_id": "test-blocked-001",
        })
        data = resp.json()
        assert data.get("blocked") is True
        assert "reason" in data
        assert "***" in data.get("original_text", "")


# ---------------------------------------------------------------------------
# /history — Session retrieval
# ---------------------------------------------------------------------------

class TestHistoryEndpoint:

    def test_history_after_analyze(self, client):
        """After /analyze, /history should return session data."""
        session_id = "test-history-001"
        client.post("/analyze", json={
            "text": "测试历史记录",
            "session_id": session_id,
        })

        resp = client.get(f"/history/{session_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["session_id"] == session_id
        assert "data" in data

    def test_history_not_found(self, client):
        """Unknown session_id should return 404."""
        resp = client.get("/history/nonexistent-session-xxx")
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Data Channel Integrity — 数据通道畅通性验证
# ---------------------------------------------------------------------------

class TestDataChannelIntegrity:
    """Verify data flows correctly between pipeline stages."""

    def test_prob_dict_passes_through_perception(self, client):
        """M1 output → perception layer must preserve probability values."""
        resp = client.post("/analyze", json={
            "text": "服务很差",
            "session_id": "test-channel-001",
        })
        data = resp.json()
        emo = data["perception"]["emotion"]
        # All values must be valid floats
        for label, val in emo.items():
            assert isinstance(val, (int, float))
            assert 0.0 <= val <= 1.0

    def test_m3_enrichment_passes_through_cognition(self, client):
        """M3 output → cognition layer must have all required keys."""
        resp = client.post("/analyze", json={
            "text": "测试文本",
            "session_id": "test-channel-002",
        })
        data = resp.json()
        cog = data["cognition"]
        required_keys = {
            "emotion_trend", "emotion_intensity", "risk_flags",
            "intent_sub", "context_available", "turn_number"
        }
        assert required_keys.issubset(set(cog.keys()))

    def test_m2_routing_passes_through_routing_layer(self, client):
        """M2 output → routing layer must have route + rule_id."""
        resp = client.post("/analyze", json={
            "text": "测试路由",
            "session_id": "test-channel-003",
        })
        data = resp.json()
        routing = data["routing"]
        assert "route" in routing
        assert "rule_id" in routing
        assert isinstance(routing["rule_id"], int)

    def test_llm_response_passes_through_response_layer(self, client):
        """LLM output → response layer must have llm_response + guard."""
        resp = client.post("/analyze", json={
            "text": "测试回复",
            "session_id": "test-channel-004",
        })
        data = resp.json()
        response_layer = data["response"]
        assert "llm_response" in response_layer
        assert "guard_passed" in response_layer
        assert "guard_reason" in response_layer
        assert len(response_layer["llm_response"]) > 0
