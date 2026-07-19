"""
Intent Decomposer (Module 2) - Async LLM Intent Analysis

Provides async intent decomposition using GLM API calls following AGENTS.md specifications.
"""
import os
import json
import logging
from typing import List, Dict, Any
from openai import AsyncOpenAI
from dotenv import load_dotenv

from src.m3.config import M3Config
from src.m3.models import ProbDict

# Load environment variables
load_dotenv()


class IntentDecomposer:
    """
    Intent decomposer (Module 2) - async LLM calls

    Decomposes compound intents into sub-intents using async GLM API calls.
    Follows AGENTS.md specifications for LLM API usage.
    """

    def __init__(self, config: M3Config):
        """
        Initialize IntentDecomposer with configuration

        Args:
            config: M3Config instance with cognitive layer settings
        """
        self.config = config
        self.client = AsyncOpenAI(
            api_key=os.getenv("ZHIPU_API_KEY"),
            base_url=os.getenv("ZHIPU_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
        )
        self.logger = logging.getLogger(__name__)

        # System prompt for intent decomposition
        self._system_prompt = """你是一个专业的意图分解助手。你的任务是将用户输入分解为一个或多个子意图。

请分析用户的文本和主要意图，识别其中包含的具体子意图。

输出格式（JSON）：
{
    "sub_intents": [
        {"intent": "意图类型（投诉/咨询/建议/表扬）", "target": "意图对象（如：服务质量、配送速度）", "confidence": 置信度0.0-1.0}
    ]
}

规则：
1. intent 必须是以下之一：投诉、咨询、建议、表扬
2. target 应该具体描述意图针对的对象或方面
3. confidence 表示你对这个子意图的置信度（0.0到1.0）
4. 如果只有一个意图，返回单个元素的数组
5. 如果没有明确的子意图，返回空数组
6. 确保输出是有效的 JSON 格式

示例：
输入："你们的服务太差了，建议改进"
主要意图："投诉"
输出：
{
    "sub_intents": [
        {"intent": "投诉", "target": "服务质量", "confidence": 0.8},
        {"intent": "建议", "target": "服务改进", "confidence": 0.7}
    ]
}"""

    async def decompose(
        self,
        text: str,
        intent: str,
        prob_dict: ProbDict
    ) -> List[Dict[str, Any]]:
        """
        Decompose compound intent using async LLM call

        Follows AGENTS.md specifications:
        - AsyncOpenAI client
        - response_format={"type": "json_object"}
        - timeout=30, temperature=0.1-0.2
        - logging for success/failure

        Args:
            text: User's input text
            intent: Coarse-grained intent (投诉/咨询/建议/表扬)
            prob_dict: Probability distribution from M1 model

        Returns:
            List of sub-intents: [{"intent": str, "target": str, "confidence": float}]
            Returns empty list on failure or no sub-intents found
        """
        try:
            # Build user message with text and intent
            user_message = f"文本: {text}\n主要意图: {intent}"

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
                self.logger.warning("Intent decomposition failed: Empty response content")
                return []

            result = json.loads(content)
            sub_intents = result.get('sub_intents', [])

            self.logger.info(
                f"Intent decomposition successful: {len(sub_intents)} sub-intents "
                f"extracted from '{intent}' intent"
            )

            return sub_intents

        except json.JSONDecodeError as e:
            self.logger.warning(f"Intent decomposition failed (invalid JSON): {e}")
            return []

        except Exception as e:
            self.logger.warning(f"Intent decomposition failed: {e}")
            return []
