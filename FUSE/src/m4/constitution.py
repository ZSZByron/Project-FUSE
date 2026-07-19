"""
M4 Constitution Defense Middleware

Provides content safety filtering via banned keyword detection
and timeout-based degradation for downstream pipeline protection.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Dict, Tuple

import yaml


class ConstitutionDefense:
    """Content safety middleware that checks user input against banned keywords.

    Wraps downstream coroutines with timeout protection and returns
    degraded responses on failure.
    """

    DESENSITIZATION_TEMPLATE: str = (
        "您的消息因包含敏感内容，已进行安全处理。请修改后重新提交。"
    )

    def __init__(self, config: Any) -> None:
        """Load banned keywords from YAML config.

        Args:
            config: M4Config instance providing ``banned_keywords_path``.
        """
        self.config: Any = config
        self.keywords: list[str] = []
        kw_path: str | None = getattr(config, "banned_keywords_path", None)
        if kw_path and os.path.exists(kw_path):
            with open(kw_path, "r", encoding="utf-8") as f:
                data: dict[str, Any] = yaml.safe_load(f) or {}
            self.keywords = data.get("keywords", [])

    def check_keywords(self, text: str) -> Tuple[bool, str]:
        """Check *text* for banned keywords.

        Returns:
            A tuple ``(blocked, reason)``.  *blocked* is ``True`` when a
            banned keyword is found; *reason* contains the match type.
        """
        text_lower: str = text.lower()
        for kw in self.keywords:
            if kw.lower() in text_lower:
                return True, "keyword_match"
        return False, ""

    def get_blocked_response(
        self, original_text: str, reason: str
    ) -> Dict[str, Any]:
        """Build a ``BlockedResponse``-shaped dict for a flagged input.

        Truncates the original text for safety — only the first 10
        characters are preserved, the rest are masked.
        """
        masked: str = (
            original_text[:10] + "***" if len(original_text) > 10 else "***"
        )
        return {
            "blocked": True,
            "reason": reason,
            "original_text": masked,
        }

    async def execute_with_timeout(
        self, coro: Any, timeout: float
    ) -> Any:
        """Wrap *coro* with *timeout* seconds.

        Returns a ``DegradedResponse``-shaped dict on ``TimeoutError``.
        """
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            return {
                "degraded": True,
                "reason": "timeout",
                "prob_dict": None,
                "fallback_response": "系统繁忙，请稍后重试。",
            }
