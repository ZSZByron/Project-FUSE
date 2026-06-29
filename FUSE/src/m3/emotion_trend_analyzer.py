"""
Emotion Trend Analyzer (Module 2) - Async LLM Trend Analysis

Provides async emotion trend analysis using GLM API calls following AGENTS.md specifications
and calling the shared trend algorithm from trend.py for rule-based fallback.
"""
import os
import json
import logging
from typing import List, Dict, Any
from openai import AsyncOpenAI
from dotenv import load_dotenv

from src.m3.config import M3Config
from src.m3.trend import detect_emotion_trend, EmotionTrend

# Load environment variables
load_dotenv()


class EmotionTrendAnalyzer:
    """
    Emotion trend analyzer (Module 2) - async LLM calls + trend.py

    Analyzes emotion trends using async GLM API calls with rule-based fallback.
    Follows AGENTS.md specifications for LLM API usage.
    Calls shared trend algorithm from trend.py for rule-based baseline.
    """

    def __init__(self, config: M3Config):
        """
        Initialize EmotionTrendAnalyzer with configuration

        Args:
            config: M3Config instance with cognitive layer settings
        """
        self.config = config
        self.client = AsyncOpenAI(
            api_key=os.getenv("ZHIPU_API_KEY"),
            base_url=os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
        )
        self.logger = logging.getLogger(__name__)

        # System prompt for emotion trend analysis
        self._system_prompt = """你是一个专业的情感趋势分析助手。你的任务是从情感序列中分析趋势。

请分析用户的情感序列，识别其中包含的情感趋势。

输出格式（JSON）：
{
    "trend": "trend_type",
    "intensity": 0.0-1.0,
    "risk_level": "风险等级（低/中/高）",
    "explanation": "简短解释"
}

规则：
1. trend 必须是以下之一：escalating（升级）、decreasing（降级）、oscillating（振荡）、stable（稳定）、first_turn（首轮）
2. intensity 表示情感强度，0.0-1.0
3. risk_level 表示风险等级：低、中、高
4. explanation 简短解释你的分析结果

示例：
输入：["中性", "负面", "负面"]
输出：
{
    "trend": "escalating",
    "intensity": 0.8,
    "risk_level": "高",
    "explanation": "情感从中性转为负面并保持负面状态，呈升级趋势"
}"""

    async def analyze(
        self,
        text: str,
        emotion_sequence: List[str]
    ) -> Dict[str, Any]:
        """
        Analyze emotion trend using async LLM call with rule-based fallback

        Follows AGENTS.md specifications:
        - AsyncOpenAI client
        - response_format={"type": "json_object"}
        - timeout=30, temperature=0.1-0.2
        - logging for success/failure
        - Calls detect_emotion_trend() for rule-based baseline
        - LLM result overrides rule-based when available

        Args:
            text: User's input text (for context, not used in current implementation)
            emotion_sequence: Coarse-grained emotion sequence (正面/中性/负面)

        Returns:
            Dict with:
            - trend: str (LLM result or rule-based fallback)
            - confidence: float (0.0-1.0)
            - rule_based_trend: str (rule-based baseline for comparison)
            - intensity: float (if LLM provides, else 0.5)
            - risk_level: str (if LLM provides, else "中")
            - explanation: str (if LLM provides, else "")
        """
        # Rule-based baseline using shared algorithm
        rule_based_trend = detect_emotion_trend(emotion_sequence)

        try:
            # Build user message with emotion sequence
            emotion_str = "、".join(emotion_sequence)
            user_message = f"情感序列: {emotion_str}"

            # Call LLM API following AGENTS.md specifications
            response = await self.client.chat.completions.create(
                model=self.config.llm_model,
                messages=[
                    {"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=self.config.llm_temperature,
                max_tokens=200,
                response_format={"type": "json_object"},
                timeout=self.config.llm_timeout
            )

            # Parse response
            content = response.choices[0].message.content
            if content is None:
                self.logger.warning("Emotion trend analysis failed: Empty response content")
                return self._build_fallback_result(rule_based_trend)

            result = json.loads(content)

            # Extract LLM trend
            llm_trend = result.get('trend', '')

            # Return LLM result with rule-based baseline
            self.logger.info(
                f"Emotion trend analysis successful: LLM trend='{llm_trend}', "
                f"Rule-based trend='{rule_based_trend.value}'"
            )

            return {
                "trend": llm_trend if llm_trend else rule_based_trend.value,
                "confidence": result.get('intensity', 0.7),
                "rule_based_trend": rule_based_trend.value,
                "intensity": result.get('intensity', 0.5),
                "risk_level": result.get('risk_level', "中"),
                "explanation": result.get('explanation', "")
            }

        except json.JSONDecodeError as e:
            self.logger.warning(f"Emotion trend analysis failed (invalid JSON): {e}")
            return self._build_fallback_result(rule_based_trend)

        except Exception as e:
            self.logger.warning(f"LLM trend analysis failed: {e}")
            return self._build_fallback_result(rule_based_trend)

    def _build_fallback_result(self, rule_based_trend: EmotionTrend) -> Dict[str, Any]:
        """
        Build fallback result when LLM analysis fails

        Args:
            rule_based_trend: Rule-based trend from detect_emotion_trend()

        Returns:
            Dict with rule-based trend and default confidence
        """
        return {
            "trend": rule_based_trend.value,
            "confidence": 0.6,  # Lower confidence when fallback
            "rule_based_trend": rule_based_trend.value,
            "intensity": 0.5,
            "risk_level": "中",
            "explanation": "LLM分析失败，使用规则基线结果"
        }
