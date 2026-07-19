"""
PromptBuilder - M4 Prompt Construction

Brace escaping for RuleEngine.format() safety.
"""

from typing import Any, Tuple


class PromptBuilder:
    """Handles prompt construction with brace escaping for RuleEngine.format() safety."""

    @staticmethod
    def escape_for_format(text: str) -> str:
        """Escape curly braces in user input to prevent .format() injection."""
        return text.replace("{", "{{").replace("}", "}}")

    def build_prompt(
        self, rule_engine: Any, rule_id: int, user_text: str
    ) -> Tuple[str, str]:
        """Build a safe prompt by escaping user text before calling RuleEngine.bind().

        Args:
            rule_engine: RuleEngine instance with .bind(rule_id, text) method
            rule_id: Rule ID to look up
            user_text: Raw user input text

        Returns:
            Tuple of (rule_desc, prompt) from RuleEngine.bind()
        """
        safe_text: str = self.escape_for_format(user_text)
        rule_desc: str
        prompt: str
        rule_desc, prompt = rule_engine.bind(rule_id, safe_text)
        return rule_desc, prompt
