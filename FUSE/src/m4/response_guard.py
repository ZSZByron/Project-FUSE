"""
ResponseGuard - M4 Response Security Layer

PII detection and sensitive keyword rescan for LLM outputs.
"""

import re
from typing import Tuple, List


class ResponseGuard:
    """Security layer: PII detection + sensitive keyword rescan."""

    PII_PATTERNS = {
        "phone": r"1[3-9]\d{9}",
        "id_card": r"\d{17}[\dXx]",
        "bank_card": r"\d{16,19}",
        "email": r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}",
    }

    def __init__(self, banned_keywords: List[str] | None = None):
        self.banned_keywords: List[str] = list(banned_keywords) if banned_keywords is not None else []

    def check(self, llm_response: str) -> Tuple[bool, str]:
        """Check LLM response for PII and sensitive content.

        Returns:
            Tuple of (passed, reason). passed=True means safe.
        """
        for pii_type, pattern in self.PII_PATTERNS.items():
            if re.search(pattern, llm_response):
                return False, f"pii:{pii_type}"

        for kw in self.banned_keywords:
            if kw.lower() in llm_response.lower():
                return False, "keyword_rescan"

        return True, ""

    def sanitize(self, llm_response: str) -> str:
        """Mask PII in the response text."""
        result: str = llm_response
        # Mask phone numbers: 13812345678 → 138****5678
        result = re.sub(r"(1[3-9]\d)\d{4}(\d{4})", r"\1****\2", result)
        # Mask ID cards: keep first 4 and last 4
        result = re.sub(r"(\d{4})\d{10}([\dXx]{4})", r"\1**********\2", result)
        # Mask emails: keep first 2 chars
        result = re.sub(
            r"([a-zA-Z0-9]{2})[a-zA-Z0-9._%+-]*@", r"\1***@", result
        )
        # Mask bank cards: keep first 4 and last 4
        result = re.sub(r"(\d{4})\d{8,11}(\d{4})", r"\1********\2", result)
        return result
