"""
M4 PipelineOrchestrator - Core Orchestration Module

Ties together M1 (perception), M2 (routing), M3 (cognition), LLM, and
security layers into a single analyze() pipeline.

Pipeline stages:
    Stage 0: Constitution Defense (keyword filter)
    Stage 1: M1 Perception (predict)
    Stage 2: M3 Cognition (enrich, with timeout + normalization)
    Stage 3: M2 Routing + RuleEngine (match + bind)
    Stage 4: LLM Response + Guard (call + check/sanitize)
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Tuple, cast

from src.m4.config import M4Config
from src.m4.constitution import ConstitutionDefense
from src.m4.llm_client import AsyncLLMClient
from src.m4.predictor import MTLPredictor
from src.m4.prompt_builder import PromptBuilder
from src.m4.response_guard import ResponseGuard
from src.m4.session_manager import SessionManager

from src.m3.config import M3Config
from src.m3.pipeline import CognitivePipeline
from src.m3.models import ProbDict

from src.m2.state_matcher import StateMatcher
from src.m2.rule_engine import RuleEngine


class PipelineOrchestrator:
    """Full pipeline orchestrator connecting M1/M2/M3 + LLM + guard layers.

    Instantiate once and call ``analyze()`` per request.
    """

    def __init__(self, config: M4Config) -> None:
        self.config: M4Config = config

        # M4 component layer
        self.predictor: MTLPredictor = MTLPredictor(config)
        self.constitution: ConstitutionDefense = ConstitutionDefense(config)
        self.llm_client: AsyncLLMClient = AsyncLLMClient(config)
        self.response_guard: ResponseGuard = ResponseGuard(
            self.constitution.keywords
        )
        self.session_manager: SessionManager = SessionManager(
            config.session_ttl, config.max_sessions
        )
        self.prompt_builder: PromptBuilder = PromptBuilder()

        # M3 black box (准则5: treat M3 as opaque enrichment provider)
        m3_config: M3Config = M3Config.from_yaml(config.cognitive_config_path)
        self.cognitive_pipeline: CognitivePipeline = CognitivePipeline(m3_config)

        # M2 routing + rule engine
        self.state_matcher: StateMatcher = StateMatcher(config.label_maps_path)
        self.rule_engine: RuleEngine = RuleEngine(config.rules_path)

        # Per-request accumulator; reset at start of analyze()
        self.pipeline_steps: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Post-M3 normalization — fixes M3 fallback key deficiency
    # ------------------------------------------------------------------

    def _normalize_m3_output(
        self, raw: Dict[str, Any], prob_dict: ProbDict
    ) -> Dict[str, Any]:
        """Ensure all UI-required keys exist.

        Missing keys get safe defaults derived from prob_dict.  Does NOT
        overwrite values already set by M3 (normal path).
        """
        raw.setdefault("emotion_trend", "unknown")
        raw.setdefault(
            "emotion_intensity", max(prob_dict["emotion"].values())
        )
        raw.setdefault("risk_flags", [])
        raw.setdefault("context_available", False)
        raw.setdefault("turn_number", 1)
        raw.setdefault("intent_sub", [])
        raw.setdefault("trend_analysis", {})
        raw.setdefault("m3_version", "unknown")
        return raw

    # ------------------------------------------------------------------
    # Main pipeline
    # ------------------------------------------------------------------

    async def analyze(self, text: str, session_id: str) -> Dict[str, Any]:
        """Run the full pipeline: Constitution → M1 → M3 → M2 → LLM → Guard.

        Returns an AnalyzeResponse-shaped dict.  On constitution block,
        returns a BlockedResponse-shaped dict immediately.
        """
        self.pipeline_steps = []
        t_start: float = time.time()

        # ----------------------------------------------------------
        # Stage 0: Constitution Defense
        # ----------------------------------------------------------
        t0: float = time.time()
        blocked, reason = self.constitution.check_keywords(text)
        if blocked:
            self.pipeline_steps.append(
                {
                    "stage": "constitution_defense",
                    "status": "blocked",
                    "reason": reason,
                    "duration_ms": (time.time() - t0) * 1000,
                }
            )
            return self.constitution.get_blocked_response(text, reason)

        self.pipeline_steps.append(
            {
                "stage": "constitution_defense",
                "status": "success",
                "duration_ms": (time.time() - t0) * 1000,
            }
        )

        # ----------------------------------------------------------
        # Stage 1: M1 Perception
        # ----------------------------------------------------------
        t1: float = time.time()
        prob_dict_raw: Dict[str, Dict[str, float]] = (
            await self.predictor.predict(text)
        )
        prob_dict: ProbDict = cast(ProbDict, prob_dict_raw)
        self.pipeline_steps.append(
            {
                "stage": "m1_perception",
                "status": "success",
                "duration_ms": (time.time() - t1) * 1000,
            }
        )

        # ----------------------------------------------------------
        # Stage 2: M3 Cognition (timeout + normalization)
        # ----------------------------------------------------------
        t2: float = time.time()
        raw_enriched: Dict[str, Any]
        try:
            raw_enriched = await asyncio.wait_for(
                self.cognitive_pipeline.process(
                    prob_dict, text, session_id
                ),
                timeout=self.config.pipeline_timeout,
            )
        except asyncio.TimeoutError:
            raw_enriched = dict(prob_dict)
            raw_enriched["context_available"] = False
            raw_enriched["turn_number"] = 1
            raw_enriched["risk_flags"] = ["m3_timeout"]
        except Exception:
            raw_enriched = dict(prob_dict)
            raw_enriched["context_available"] = False
            raw_enriched["turn_number"] = 1
            raw_enriched["risk_flags"] = ["m3_error"]

        enriched: Dict[str, Any] = self._normalize_m3_output(
            raw_enriched, prob_dict
        )
        self.pipeline_steps.append(
            {
                "stage": "m3_cognition",
                "status": "success",
                "duration_ms": (time.time() - t2) * 1000,
            }
        )

        # ----------------------------------------------------------
        # Stage 3: M2 Routing + RuleEngine
        # ----------------------------------------------------------
        t3: float = time.time()
        route: str
        rule_id: int
        route, rule_id = self.state_matcher.match(enriched)
        rule_desc: str
        prompt: str
        rule_desc, prompt = self.prompt_builder.build_prompt(
            self.rule_engine, rule_id, text
        )
        # Route confidence (OPT-8): weighted max prob blend
        route_confidence: float = (
            max(prob_dict["emotion"].values()) * 0.5
            + max(prob_dict["intent"].values()) * 0.5
        )
        self.pipeline_steps.append(
            {
                "stage": "m2_routing",
                "status": "success",
                "route": route,
                "rule_id": rule_id,
                "route_confidence": route_confidence,
                "duration_ms": (time.time() - t3) * 1000,
            }
        )

        # ----------------------------------------------------------
        # Stage 4: LLM Response + Guard
        # ----------------------------------------------------------
        t4: float = time.time()
        llm_response: str
        tokens: Dict[str, Any]
        llm_response, tokens = await self.llm_client.call(
            prompt, system_prompt=rule_desc
        )
        guard_passed: bool
        guard_reason: str
        guard_passed, guard_reason = self.response_guard.check(llm_response)
        if not guard_passed:
            llm_response = self.response_guard.sanitize(llm_response)
            guard_passed = True
            guard_reason = "sanitized"
        self.pipeline_steps.append(
            {
                "stage": "llm_response",
                "status": "success",
                "tokens_in": tokens.get("tokens_in"),
                "tokens_out": tokens.get("tokens_out"),
                "guard_passed": guard_passed,
                "guard_reason": guard_reason,
                "duration_ms": (time.time() - t4) * 1000,
            }
        )

        # ----------------------------------------------------------
        # Post-pipeline: session management + cleanup
        # ----------------------------------------------------------
        self.session_manager.touch(session_id)
        self.session_manager.put(session_id, enriched)
        expired: List[str] = self.session_manager.cleanup_expired()
        if expired:
            self.session_manager.cleanup_m3_histories(
                self.cognitive_pipeline, expired
            )

        total_elapsed: float = (time.time() - t_start) * 1000

        return {
            "text": text,
            "prob_dict": prob_dict,
            "enriched_prob_dict": enriched,
            "route": route,
            "rule_id": rule_id,
            "rule_desc": rule_desc,
            "llm_response": llm_response,
            "pipeline_steps": self.pipeline_steps,
            "processing_time_ms": total_elapsed,
            "emotion_vector": None,
            "route_confidence": route_confidence,
            "guard_passed": guard_passed,
            "guard_reason": guard_reason,
            "session_id": session_id,
        }
