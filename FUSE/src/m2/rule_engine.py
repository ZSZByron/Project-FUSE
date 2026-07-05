"""
RuleEngine Module

Provides independent rule library management with fallback support.
Extracted from router.py to enable externalized rule configuration.
"""

from typing import Tuple, Dict, Optional
import yaml


class RuleEngine:
    """
    Manages rule library loaded from YAML configuration.

    Provides rule binding with fallback to generic rule when rule_id not found.
    """

    # Generic fallback rule (from router.py:196)
    FALLBACK_RULE = "【通用法则】根据用户意图和情感，提供适当响应"

    # Fallback prompt template
    FALLBACK_TEMPLATE = """你是一个专业的客服助手。请根据以下法则处理用户评论。

**法则**：{strategy}

**用户评论**：{text}

请按照法则要求，生成适当的响应。"""

    def __init__(self, rules_path: str = "src/shared/rules.yaml"):
        """
        Initialize RuleEngine with rule library from YAML file.

        Args:
            rules_path: Path to rules.yaml configuration file
        """
        self.rules_path = rules_path
        self.rules, self.fallback = self._load_rules(rules_path)

    def _load_rules(self, rules_path: str) -> Tuple[Dict, str]:
        """
        Load rules from YAML file.

        Args:
            rules_path: Path to rules.yaml file

        Returns:
            Tuple of (rules_dict, fallback_text)
        """
        try:
            with open(rules_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                rules = data.get('rules', {})
                fallback = data.get('fallback', self.FALLBACK_RULE)
                return rules, fallback
        except FileNotFoundError:
            return {}, self.FALLBACK_RULE
        except yaml.YAMLError:
            return {}, self.FALLBACK_RULE

    def bind(self, rule_id: int, text: str) -> Tuple[str, str]:
        """
        Bind rule_id and text to generate rule description and full prompt.

        Args:
            rule_id: Rule identifier (0-14 for specific rules, any other for fallback)
            text: User comment text

        Returns:
            Tuple of (rule_description, full_prompt)
            - rule_description: Strategy text from the rule
            - full_prompt: Complete prompt with strategy and text interpolated
        """
        if rule_id in self.rules:
            rule_key = rule_id
        elif str(rule_id) in self.rules:
            rule_key = str(rule_id)
        else:
            rule_desc = self.get_fallback()
            prompt = self.FALLBACK_TEMPLATE.format(strategy=rule_desc, text=text)
            return rule_desc, prompt

        rule_data = self.rules[rule_key]
        strategy = rule_data['strategy']
        template = rule_data['prompt_template']

        rule_desc = f"【{rule_data['state']}】{strategy}"
        prompt = template.format(strategy=strategy, text=text)

        return rule_desc, prompt

    def get_fallback(self) -> str:
        """
        Get generic fallback rule description.

        Returns:
            Fallback rule description string
        """
        return self.fallback
