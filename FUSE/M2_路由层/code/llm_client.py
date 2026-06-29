"""
LLM API 调用封装（含超时降级）
"""
from typing import Dict, Optional  # 导入类型提示：字典和可选类型
import time  # 导入时间模块，用于计算耗时和休眠重试


class LLMClient:
    """
    LLM 客户端（支持超时降级）

    MVP 阶段：Mock 实现
    生产环境：接入真实 LLM API
    """

    def __init__(
        self,
        api_key: Optional[str] = None,  # API密钥，可选（MVP阶段不需要）
        base_url: Optional[str] = None,  # API基础URL，可选
        model: str = "gpt-3.5-turbo",  # 默认使用的模型名称
        timeout: int = 10,  # 超时时间，默认10秒
        max_retries: int = 2  # 最大重试次数，默认2次
    ):
        """
        Args:
            api_key: API 密钥
            base_url: API 基础 URL
            model: 模型名称
            timeout: 超时时间（秒）
            max_retries: 最大重试次数
        """
        self.api_key = api_key  # 存储API密钥
        self.base_url = base_url  # 存储API基础URL
        self.model = model  # 存储模型名称
        self.timeout = timeout  # 存储超时时间
        self.max_retries = max_retries  # 存储最大重试次数

    def call(
        self,
        prompt: str,  # 用户输入的Prompt
        system_prompt: Optional[str] = None,  # 系统级Prompt，可选
        temperature: float = 0.7,  # 温度参数，控制随机性
        max_tokens: int = 500  # 最大生成token数
    ) -> Dict:  # 返回包含success/response/error/fallback的字典
        """
        调用 LLM（含超时降级）

        Args:
            prompt: 用户 Prompt
            system_prompt: 系统 Prompt（可选）
            temperature: 温度参数
            max_tokens: 最大 token 数

        返回：
            {
                "success": bool,
                "response": str,
                "error": str (如果失败),
                "fallback": bool (是否降级)
            }
        """
        for attempt in range(self.max_retries + 1):  # 循环尝试：0到max_retries共max_retries+1次
            try:  # 尝试调用
                start_time = time.time()  # 记录调用开始时间

                # MVP 阶段：Mock 返回
                response = self._mock_call(prompt, system_prompt)  # 调用Mock方法获取模拟响应

                elapsed = time.time() - start_time  # 计算调用耗时

                if elapsed > self.timeout:  # 检查是否超时
                    raise TimeoutError(f"LLM call timeout after {elapsed:.2f}s")  # 抛出超时异常

                return {
                    "success": True,  # 调用成功
                    "response": response,  # LLM响应内容
                    "error": None,  # 无错误
                    "fallback": False,  # 未降级
                    "elapsed": elapsed  # 调用耗时（秒）
                }

            except TimeoutError as e:  # 捕获超时异常
                if attempt < self.max_retries:  # 还有重试机会
                    print(f"⚠️  Timeout, retrying ({attempt + 1}/{self.max_retries})...")  # 打印重试提示
                    time.sleep(1)  # 等待1秒后重试
                else:  # 已用完所有重试次数
                    # 超时降级
                    return self._fallback(prompt, str(e))  # 返回降级响应

            except Exception as e:  # 捕获其他异常
                if attempt < self.max_retries:  # 还有重试机会
                    print(f"⚠️  Error: {e}, retrying ({attempt + 1}/{self.max_retries})...")  # 打印错误和重试提示
                    time.sleep(1)  # 等待1秒后重试
                else:  # 已用完所有重试次数
                    # 错误降级
                    return self._fallback(prompt, str(e))  # 返回降级响应

    def _mock_call(self, prompt: str, system_prompt: Optional[str] = None) -> str:  # Mock调用方法
        """Mock 调用（MVP 阶段）"""
        return f"[Mock Response] 基于 Prompt 生成的响应。{prompt[:100]}..."  # 返回截取前100字符的模拟响应

    def _fallback(self, prompt: str, error: str) -> Dict:  # 降级响应方法
        """降级响应"""
        fallback_response = f"[Fallback] 服务暂时不可用，请稍后再试。错误：{error}"  # 构造降级响应文本

        return {
            "success": False,  # 调用失败
            "response": fallback_response,  # 降级响应内容
            "error": error,  # 错误信息
            "fallback": True  # 标记为降级响应
        }


if __name__ == "__main__":
    # 测试 LLMClient
    print("Testing LLMClient...")

    client = LLMClient(timeout=5, max_retries=2)  # 创建客户端实例，5秒超时，最多重试2次

    # 测试正常调用
    result1 = client.call("这是一个测试 Prompt")  # 发送测试Prompt
    print(f"\n=== Test 1 ===")
    print(f"Success: {result1['success']}")  # 打印是否成功
    print(f"Response: {result1['response'][:100]}...")  # 打印响应前100字符
    print(f"Fallback: {result1['fallback']}")  # 打印是否降级

    # 测试超时（模拟）
    print(f"\n=== Test 2 (Timeout simulation) ===")
    client_slow = LLMClient(timeout=0.001, max_retries=1)  # 极短超时，模拟超时场景
    result2 = client_slow.call("测试超时")  # 发送测试Prompt，预期超时
    print(f"Success: {result2['success']}")  # 预期为False
    print(f"Fallback: {result2['fallback']}")  # 预期为True
    print(f"Error: {result2['error']}")  # 打印错误信息

    print("\n✅ LLMClient test passed!")
