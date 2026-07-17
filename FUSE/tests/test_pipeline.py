"""
M4 Pipeline Unit Tests — 数据通道全链路单元测试

Tests each pipeline stage independently to verify data integrity:
    - MTLPredictor (Mock mode): keyword-based probability output
    - ResponseAdapter: flat dict → 4-layer nested structure
    - ResponseGuard: PII + keyword rescan
    - SessionManager: TTL + LRU + history
    - ConstitutionDefense: keyword blocking + masking
    - PromptBuilder: brace escaping + rule binding

Run: cd FUSE && python -m pytest tests/test_pipeline.py -v
"""
import os
import sys
import asyncio
import time

# Ensure FUSE/ is on sys.path for `src.*` imports
FUSE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if FUSE_ROOT not in sys.path:
    sys.path.insert(0, FUSE_ROOT)

import pytest
from src.m4.predictor import MTLPredictor
from src.m4.response_adapter import ResponseAdapter
from src.m4.response_guard import ResponseGuard
from src.m4.session_manager import SessionManager
from src.m4.constitution import ConstitutionDefense
from src.m4.prompt_builder import PromptBuilder
from src.m4.config import M4Config


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_config():
    """Minimal M4Config for mock mode testing (no YAML needed)."""
    cfg = M4Config()
    cfg.mock_mode = True
    cfg.model_weights_path = ""  # force mock
    cfg.banned_keywords_path = ""
    return cfg


@pytest.fixture
def predictor(mock_config):
    return MTLPredictor(mock_config)


@pytest.fixture
def guard():
    return ResponseGuard(banned_keywords=["违禁词", "forbidden"])


@pytest.fixture
def session_mgr():
    return SessionManager(ttl_seconds=2, max_sessions=3)


@pytest.fixture
def constitution(mock_config):
    return ConstitutionDefense(mock_config)


@pytest.fixture
def prompt_builder():
    return PromptBuilder()


# ---------------------------------------------------------------------------
# MTLPredictor — M1 感知层
# ---------------------------------------------------------------------------

class TestPredictor:
    """Verify MTLPredictor mock-mode output contract."""

    def test_predict_returns_emotion_and_intent(self, predictor):
        """Output must have 'emotion' and 'intent' keys."""
        result = asyncio.get_event_loop().run_until_complete(
            predictor.predict("你好")
        )
        assert "emotion" in result
        assert "intent" in result

    def test_emotion_keys_are_coarse_grained(self, predictor):
        """Emotion keys must be 正面/中性/负面."""
        result = asyncio.get_event_loop().run_until_complete(
            predictor.predict("测试")
        )
        assert set(result["emotion"].keys()) == {"正面", "中性", "负面"}

    def test_intent_keys_are_coarse_grained(self, predictor):
        """Intent keys must be 投诉/咨询/建议/表扬."""
        result = asyncio.get_event_loop().run_until_complete(
            predictor.predict("测试")
        )
        assert set(result["intent"].keys()) == {"投诉", "咨询", "建议", "表扬"}

    def test_probabilities_sum_to_one(self, predictor):
        """All probability distributions must sum to ~1.0."""
        result = asyncio.get_event_loop().run_until_complete(
            predictor.predict("这个服务太差了，我要投诉")
        )
        assert abs(sum(result["emotion"].values()) - 1.0) < 0.01
        assert abs(sum(result["intent"].values()) - 1.0) < 0.01

    def test_complaint_keyword_boosts_negative_and_complaint(self, predictor):
        """Complaint keywords should boost 负面 emotion and 投诉 intent."""
        result = asyncio.get_event_loop().run_until_complete(
            predictor.predict("服务太差了，我要投诉退款")
        )
        # 负面 should be the dominant emotion
        assert result["emotion"]["负面"] == max(result["emotion"].values())
        # 投诉 should be the dominant intent
        assert result["intent"]["投诉"] == max(result["intent"].values())

    def test_praise_keyword_boosts_positive_and_praise(self, predictor):
        """Praise keywords should boost 正面 emotion and 表扬 intent."""
        result = asyncio.get_event_loop().run_until_complete(
            predictor.predict("服务很好，非常满意，谢谢")
        )
        assert result["emotion"]["正面"] == max(result["emotion"].values())
        assert result["intent"]["表扬"] == max(result["intent"].values())

    def test_all_probabilities_in_valid_range(self, predictor):
        """All probabilities must be 0.0 ≤ p ≤ 1.0."""
        result = asyncio.get_event_loop().run_until_complete(
            predictor.predict("随机文本")
        )
        for dist_name, dist in result.items():
            for label, prob in dist.items():
                assert 0.0 <= prob <= 1.0, f"{dist_name}.{label}={prob} out of range"


# ---------------------------------------------------------------------------
# ResponseAdapter — 管道扁平 → API嵌套
# ---------------------------------------------------------------------------

class TestResponseAdapter:
    """Verify flat → nested response transformation."""

    def test_full_nested_structure(self):
        """to_nested must produce all 4 layers + metadata."""
        raw = {
            "prob_dict": {
                "emotion": {"正面": 0.1, "中性": 0.2, "负面": 0.7},
                "intent": {"投诉": 0.8, "咨询": 0.1, "建议": 0.05, "表扬": 0.05},
            },
            "enriched_prob_dict": {
                "emotion_trend": "上升",
                "emotion_intensity": 0.7,
                "risk_flags": ["high_intensity"],
                "intent_sub": [{"intent": "投诉", "target": "服务", "confidence": 0.9}],
                "context_available": True,
                "turn_number": 2,
            },
            "route": "投诉-负面",
            "rule_id": 2,
            "rule_desc": "安抚法则",
            "route_confidence": 0.75,
            "llm_response": "非常抱歉给您带来不便",
            "guard_passed": True,
            "guard_reason": "",
            "pipeline_steps": [{"stage": "m1_perception", "status": "success"}],
            "processing_time_ms": 42.5,
            "session_id": "test-session-001",
        }

        nested = ResponseAdapter.to_nested(raw)

        # Perception layer
        assert nested["perception"]["emotion"] == raw["prob_dict"]["emotion"]
        assert nested["perception"]["intent"] == raw["prob_dict"]["intent"]
        assert nested["perception"]["emotion_vector"] is None

        # Cognition layer
        assert nested["cognition"]["emotion_trend"] == "上升"
        assert nested["cognition"]["emotion_intensity"] == 0.7
        assert nested["cognition"]["risk_flags"] == ["high_intensity"]
        assert nested["cognition"]["context_available"] is True
        assert nested["cognition"]["turn_number"] == 2

        # Routing layer
        assert nested["routing"]["route"] == "投诉-负面"
        assert nested["routing"]["rule_id"] == 2
        assert nested["routing"]["route_confidence"] == 0.75

        # Response layer
        assert nested["response"]["llm_response"] == "非常抱歉给您带来不便"
        assert nested["response"]["guard_passed"] is True

        # Metadata
        assert nested["session_id"] == "test-session-001"
        assert nested["processing_time_ms"] == 42.5

    def test_empty_input_uses_defaults(self):
        """Empty raw dict should produce safe defaults, not KeyError."""
        nested = ResponseAdapter.to_nested({})
        assert nested["perception"]["emotion"] == {}
        assert nested["cognition"]["emotion_trend"] == "unknown"
        assert nested["cognition"]["emotion_intensity"] == 0.0
        assert nested["cognition"]["risk_flags"] == []
        assert nested["routing"]["route"] is None


# ---------------------------------------------------------------------------
# ResponseGuard — 安全防线
# ---------------------------------------------------------------------------

class TestResponseGuard:

    def test_clean_response_passes(self, guard):
        ok, reason = guard.check("这是一条正常的回复")
        assert ok is True
        assert reason == ""

    def test_phone_pii_detected(self, guard):
        ok, reason = guard.check("联系电话13812345678")
        assert ok is False
        assert "phone" in reason

    def test_email_pii_detected(self, guard):
        ok, reason = guard.check("发邮件到test@example.com")
        assert ok is False
        assert "email" in reason

    def test_banned_keyword_detected(self, guard):
        ok, reason = guard.check("这是一个违禁词出现")
        assert ok is False
        assert reason == "keyword_rescan"

    def test_sanitize_masks_phone(self, guard):
        masked = guard.sanitize("电话13812345678联系")
        assert "13812345678" not in masked
        assert "138****5678" in masked

    def test_sanitize_masks_email(self, guard):
        masked = guard.sanitize("邮箱testuser@example.com")
        # email local-part partially masked
        assert "testuser" not in masked


# ---------------------------------------------------------------------------
# SessionManager — 会话生命周期
# ---------------------------------------------------------------------------

class TestSessionManager:

    def test_put_and_get(self, session_mgr):
        session_mgr.put("s1", {"turn": 1})
        assert session_mgr.get("s1") == {"turn": 1}

    def test_missing_session_returns_none(self, session_mgr):
        assert session_mgr.get("nonexistent") is None

    def test_lru_eviction(self, session_mgr):
        """max_sessions=3 → 4th insert evicts oldest."""
        for i in range(4):
            session_mgr.put(f"s{i}", {"i": i})
        assert session_mgr.get("s0") is None  # evicted
        assert session_mgr.get("s3") is not None  # latest kept

    def test_ttl_expiry(self, session_mgr):
        """ttl=2s → sessions expire after 2 seconds."""
        session_mgr.put("temp", {"data": 1})
        assert session_mgr.get("temp") is not None
        time.sleep(2.5)
        expired = session_mgr.cleanup_expired()
        assert "temp" in expired
        assert session_mgr.get("temp") is None

    def test_touch_updates_timestamp(self, session_mgr):
        """touch should keep session alive within TTL."""
        session_mgr.put("alive", {"x": 1})
        time.sleep(1)
        session_mgr.touch("alive")
        time.sleep(1.5)  # total 2.5s since put, but only 1.5s since touch
        expired = session_mgr.cleanup_expired()
        assert "alive" not in expired


# ---------------------------------------------------------------------------
# ConstitutionDefense — 关键词拦截
# ---------------------------------------------------------------------------

class TestConstitutionDefense:

    def test_no_keywords_no_block(self, constitution):
        blocked, reason = constitution.check_keywords("正常的用户消息")
        assert blocked is False
        assert reason == ""

    def test_get_blocked_response_masks_text(self, constitution):
        """Blocked response should truncate text to 10 chars + '***'."""
        long_text = "这是一段很长很长的用户文本内容超过十个字"
        resp = constitution.get_blocked_response(long_text, "keyword_match")
        assert resp["blocked"] is True
        assert resp["reason"] == "keyword_match"
        assert resp["original_text"].endswith("***")
        assert len(resp["original_text"]) <= 13  # 10 chars + "***"

    def test_short_text_blocked_response(self, constitution):
        resp = constitution.get_blocked_response("短文本", "keyword_match")
        assert resp["original_text"] == "***"


# ---------------------------------------------------------------------------
# PromptBuilder — 花括号转义
# ---------------------------------------------------------------------------

class TestPromptBuilder:

    def test_escape_braces(self, prompt_builder):
        assert prompt_builder.escape_for_format("hello {world}") == "hello {{world}}"
        assert prompt_builder.escape_for_format("a {b} c") == "a {{b}} c"
        assert prompt_builder.escape_for_format("no braces") == "no braces"

    def test_escape_double_braces(self, prompt_builder):
        assert prompt_builder.escape_for_format("{{already}}") == "{{{{already}}}}"


# ---------------------------------------------------------------------------
# Import safety — types.py shadowing regression
# ---------------------------------------------------------------------------

class TestImportSafety:
    """Regression tests: ensure no module shadows Python stdlib."""

    def test_stdlib_types_module(self):
        """`types` must resolve to stdlib, not project file."""
        import types as types_mod
        assert hasattr(types_mod, "MappingProxyType")
        assert hasattr(types_mod, "ModuleType")
        assert hasattr(types_mod, "GenericAlias")
        # Must NOT be from FUSE project
        assert "FUSE" not in types_mod.__file__

    def test_m4_models_import(self):
        """src.m4.models must be importable."""
        from src.m4.models import AnalyzeRequest, AnalyzeResponse, M4Response
        assert AnalyzeRequest is not None
        assert AnalyzeResponse is not None
        assert M4Response is not None

    def test_m3_models_import(self):
        """src.m3.models must be importable."""
        from src.m3.models import ProbDict, SubIntent
        assert ProbDict is not None
        assert SubIntent is not None

    def test_full_orchestrator_import(self):
        """PipelineOrchestrator must be importable (full import chain)."""
        from src.m4.orchestrator import PipelineOrchestrator
        assert PipelineOrchestrator is not None

    def test_api_app_import(self):
        """FastAPI app must be importable."""
        from src.m4.api import app
        assert app is not None
        assert app.title == "FUSE M4 API"
