"""
M4 Async LLM Client

Multi-model fallback with circuit breaker and token tracking.
Uses AsyncOpenAI against the Zhipu GLM API.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Dict, Optional, Tuple

from openai import AsyncOpenAI


class AsyncLLMClient:
    """Async LLM caller with primary/fallback model chain and circuit breaker.

    On continuous failures exceeding ``circuit_breaker_threshold``, the
    circuit opens and a static template response is returned until
    ``circuit_breaker_reset_timeout`` seconds have elapsed (half-open retry).
    """

    def __init__(self, config: Any) -> None:
        """Initialise client from *config* (M4Config instance).

        Reads ``ZHIPU_API_KEY`` / ``ZHIPU_BASE_URL`` from environment.
        """
        self.config: Any = config

        # Model fallback chain: primary → fallback
        self.models: list[str] = [
            getattr(config, "llm_model", "glm-4-flash"),
            getattr(config, "llm_fallback_model", "glm-4-air"),
        ]
        self.timeout: float = getattr(config, "llm_timeout", 30.0)
        self.max_retries: int = getattr(config, "llm_max_retries", 3)

        self.client: AsyncOpenAI = AsyncOpenAI(
            api_key=os.getenv("ZHIPU_API_KEY", ""),
            base_url=os.getenv(
                "ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"
            ),
        )

        # Circuit breaker state
        self._circuit_open: bool = False
        self._failure_count: int = 0
        self._threshold: int = getattr(config, "circuit_breaker_threshold", 5)
        self._reset_timeout: float = getattr(
            config, "circuit_breaker_reset_timeout", 60.0
        )
        self._last_failure_time: Optional[float] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def call(
        self, prompt: str, system_prompt: str = ""
    ) -> Tuple[str, Dict[str, Any]]:
        """Call LLM with multi-model fallback.

        Returns:
            ``(response_text, token_info)`` where *token_info* contains
            ``tokens_in`` / ``tokens_out`` counts, plus optional
            ``circuit`` or ``fallback`` status flags.
        """
        # Circuit breaker: open → reject fast
        if self._circuit_open:
            if (
                self._last_failure_time is not None
                and time.time() - self._last_failure_time > self._reset_timeout
            ):
                # Half-open: allow one retry attempt
                self._circuit_open = False
                self._failure_count = 0
            else:
                return (
                    self._fallback_template(prompt),
                    {"tokens_in": 0, "tokens_out": 0, "circuit": "open"},
                )

        # Try each model in the fallback chain
        for model in self.models:
            try:
                resp = await self._call_with_retry(model, prompt, system_prompt)
                # Success → reset failure counter
                self._failure_count = 0
                tokens: Dict[str, int] = {
                    "tokens_in": resp.usage.prompt_tokens if resp.usage else 0,
                    "tokens_out": (
                        resp.usage.completion_tokens if resp.usage else 0
                    ),
                }
                return resp.choices[0].message.content, tokens
            except Exception:
                continue

        # All models failed → update circuit breaker
        self._failure_count += 1
        self._last_failure_time = time.time()
        if self._failure_count >= self._threshold:
            self._circuit_open = True

        return (
            self._fallback_template(prompt),
            {"tokens_in": 0, "tokens_out": 0, "fallback": True},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _call_with_retry(
        self,
        model: str,
        prompt: str,
        system_prompt: str = "",
    ) -> Any:
        """Call a single *model* with simple exponential back-off retry."""
        messages: list[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Cast to satisfy OpenAI SDK's ChatCompletionMessageParam requirement
        typed_messages: Any = messages

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = await asyncio.wait_for(
                    self.client.chat.completions.create(
                        model=model,
                        messages=typed_messages,
                        temperature=0.7,
                        max_tokens=500,
                    ),
                    timeout=self.timeout,
                )
                return resp
            except Exception as exc:
                last_error = exc
                await asyncio.sleep(0.5 * (attempt + 1))

        raise last_error if last_error else Exception("Unknown error")

    @staticmethod
    def _fallback_template(_prompt: str) -> str:
        """Static template response when all LLM calls fail."""
        return (
            "感谢您的反馈，我们会尽快处理您的问题。"
            "如有紧急需求，请联系人工客服。"
        )
