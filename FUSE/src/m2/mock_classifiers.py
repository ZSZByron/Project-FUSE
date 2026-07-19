"""
LLM Mock 类：用 Prompt 代工专项小模型（MVP 阶段）
"""
from typing import Dict, Optional
from abc import ABC, abstractmethod
import json
import yaml
import re


class BaseMockClassifier(ABC):
    """
    Mock 分类器基类（LLM 代工）

    MVP 阶段用 LLM 零样本判别，预留专项小模型接口
    """

    def __init__(self, mock_mode: bool = True):
        """
        Args:
            mock_mode: True = 用 LLM 代工，False = 预留专项小模型接口
        """
        self.mock_mode = mock_mode  # 存储Mock模式标志
    
    

    @abstractmethod  # 抽象方法装饰器：子类必须实现
    def build_prompt(self, text: str, context: Optional[Dict] = None) -> str:  # 构建Prompt的抽象方法
        """构建 Prompt"""
        pass  # 占位，子类实现具体逻辑

    @abstractmethod  # 抽象方法装饰器：子类必须实现
    def parse_response(self, response: str) -> Dict:  # 解析LLM返回的抽象方法
        """解析 LLM 返回"""
        pass  # 占位，子类实现具体逻辑

    def predict(self, text: str, context: Optional[Dict] = None) -> Dict:  # 预测入口方法
        """
        预测（Mock 或真实调用）

        返回：
            {
                "result": bool,  # 分类结果
                "confidence": float,  # 置信度
                "raw_response": str,  # LLM 原始返回
            }
        """
        if self.mock_mode:  # Mock模式开启
            return self._mock_predict(text, context)  # 调用Mock预测
        else:  # Mock模式关闭，使用专项小模型
            # TODO: 预留专项小模型接口
            return self._model_predict(text, context)  # 调用专项小模型预测

    def _mock_predict(self, text: str, context: Optional[Dict] = None) -> Dict:  # Mock预测方法（基类默认实现）
        """Mock 预测（占位返回）"""
        # MVP 阶段：返回固定结果，后续接入真实 LLM
        return {
            "result": True,  # 默认为 True
            "confidence": 0.5,  # 默认置信度0.5
            "raw_response": "Mock: LLM not connected"  # 占位响应文本
        }

    def _model_predict(self, text: str, context: Optional[Dict] = None) -> Dict:  # 专项小模型预测（预留）
        """专项小模型预测（预留）"""
        raise NotImplementedError("专项小模型接口待实现")  # 未实现，抛出异常


class SarcasmClassifier(BaseMockClassifier):
    """
    反讽识别 Mock（用 LLM 代工）

    任务：判断文本是否为反讽
    输入：text + 概率字典（emotion + intent）
    输出：bool（是否反讽）
    """

    def __init__(self, mock_mode: bool = True, config_path: Optional[str] = None):
        """
        Args:
            mock_mode: True = 用 LLM 代工，False = 预留专项小模型接口
            config_path: 配置文件路径，可选，用于读取阈值
        """
        super().__init__(mock_mode)
        self.config_path = config_path
        self.confidence_threshold = self._load_config().get('mock_thresholds', {}).get('sarcasm_confidence', 0.5)

    def _load_config(self) -> Dict:
        """
        加载YAML配置文件
        
        Returns:
            配置字典
        """
        if not self.config_path:
            return {}
        
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config or {}
        except (FileNotFoundError, yaml.YAMLError):
            return {}

    def _mock_predict(self, text: str, context: Optional[Dict] = None) -> Dict:
        """
        Mock 预测（降级规则示例）

        设计说明：MVP阶段用简单规则代工专项反讽模型。
        本方法用概率置信度做二次验证，与 first_layer_match 的 SARCASM_CONFLICTS 配合：
        - first_layer: 粗粒度冲突组合拦截（可能误杀）
        - 二次验证: 置信度阈值筛选，降低误杀率
        """
        prob_dict = context.get("prob_dict", {}) if context else {}

        if not prob_dict:
            return {"result": False, "confidence": 0.5, "raw_response": "Mock: 无概率字典，默认非反讽"}

        top_emotion, top_emo_prob = max(prob_dict.get("emotion", {}).items(), key=lambda x: x[1])
        top_intent, top_int_prob = max(prob_dict.get("intent", {}).items(), key=lambda x: x[1])

        if top_emo_prob < self.confidence_threshold and top_int_prob < self.confidence_threshold:
            return {
                "result": True,
                "confidence": 0.6,
                "raw_response": f"Mock: 双低置信度（emo={top_emo_prob:.2f}, int={top_int_prob:.2f}）→ 疑似反讽"
            }

        return {
            "result": False,
            "confidence": 0.6,
            "raw_response": f"Mock: 置信度足够高（emo={top_emo_prob:.2f}, int={top_int_prob:.2f}）→ 非反讽"
        }

    def build_prompt(self, text: str, context: Optional[Dict] = None) -> str:  # 构建反讽识别Prompt
        """
        构建反讽识别 Prompt

        策略：利用 emotion-intent 冲突信号
        """
        prob_dict = context.get("prob_dict", {}) if context else {}  # 从上下文提取概率字典

        # 提取 top emotion 和 intent
        if prob_dict:  # 如果有概率字典
            top_emotion = max(prob_dict.get("emotion", {}).items(), key=lambda x: x[1])[0]  # 取概率最高的情感名
            top_intent = max(prob_dict.get("intent", {}).items(), key=lambda x: x[1])[0]  # 取概率最高的意图名
            emotion_intent_info = f"\n模型预测：情感={top_emotion}, 意图={top_intent}"  # 构造模型预测信息字符串
        else:  # 无概率字典
            emotion_intent_info = ""  # 空字符串

        prompt = f"""你是一个反讽识别专家。请判断以下微博文本是否为反讽。

文本：{text}{emotion_intent_info}

判断依据：
1. 情感与意图是否冲突（如"愤怒"+"表扬"）
2. 是否使用夸张、反问、反语等修辞手法
3. 语境是否暗示字面意思的反面

请只返回一个JSON：
{{"is_sarcastic": true/false, "confidence": 0.0-1.0, "reason": "判断理由"}}"""
        return prompt

    def parse_response(self, response: str) -> Dict:
        """解析 LLM 返回"""
        try:
            result = json.loads(response.strip())
            return {
                "result": result.get("is_sarcastic", False),
                "confidence": result.get("confidence", 0.5),
                "raw_response": response
            }
        except (json.JSONDecodeError, ValueError, KeyError):
            return {
                "result": False,
                "confidence": 0.0,
                "raw_response": response
            }


class BizRelevanceChecker(BaseMockClassifier):
    """
    主体验证 Mock（用 LLM 代工）

    任务：判断文本是否与业务相关
    输入：text + 概率字典
    输出：bool（是否与业务相关）
    """

    def _mock_predict(self, text: str, context: Optional[Dict] = None) -> Dict:  # 重写Mock预测方法
        """
        Mock 预测（基于关键词的简单逻辑）

        策略：检查文本中是否包含业务关键词
        """
        # 业务关键词列表
        business_keywords = ["公司", "产品", "服务", "客服", "订单", "质量", "价格"]  # 常见业务相关关键词

        # 检查是否包含业务关键词
        has_keyword = any(keyword in text for keyword in business_keywords)  # 任一关键词出现在文本中即为True

        if has_keyword:  # 包含业务关键词
            return {
                "result": True,  # 判定为与业务相关
                "confidence": 0.7,  # 置信度0.7
                "raw_response": f"Mock: 检测到业务关键词 → 与业务相关"
            }
        else:  # 不包含业务关键词
            return {
                "result": False,  # 判定为与业务无关
                "confidence": 0.6,  # 置信度0.6
                "raw_response": f"Mock: 无业务关键词 → 与业务无关"
            }

    def build_prompt(self, text: str, context: Optional[Dict] = None) -> str:  # 构建主体验证Prompt
        """
        构建主体验证 Prompt

        策略：判断是否针对特定业务主体
        """
        prob_dict = context.get("prob_dict", {}) if context else {}  # 从上下文提取概率字典

        # 提取 top intent
        if prob_dict:  # 如果有概率字典
            top_intent = max(prob_dict.get("intent", {}).items(), key=lambda x: x[1])[0]  # 取概率最高的意图名
            intent_info = f"\n模型预测意图：{top_intent}"  # 构造意图信息字符串
        else:  # 无概率字典
            intent_info = ""  # 空字符串

        prompt = f"""你是一个业务相关性识别专家。请判断以下微博文本是否与特定业务（如某公司、某产品、某服务）相关。

文本：{text}{intent_info}

判断依据：
1. 是否明确提及具体业务主体（公司名、产品名、服务名）
2. 是否针对业务流程、服务质量、产品功能等具体方面
3. 是否为纯个人情感抒发（如"今天天气真好"）而不涉及业务

请只返回一个JSON：
{{"is_biz_relevant": true/false, "confidence": 0.0-1.0, "reason": "判断理由"}}"""  # 构建完整Prompt
        return prompt  # 返回构建好的Prompt

    def parse_response(self, response: str) -> Dict:  # 解析LLM返回的主体验证结果
        """解析 LLM 返回"""
        try:  # 尝试解析JSON
            result = json.loads(response.strip())  # 将LLM返回的JSON字符串解析为字典
            return {
                "result": result.get("is_biz_relevant", False),  # 提取业务相关性判断结果
                "confidence": result.get("confidence", 0.5),  # 提取置信度
                "raw_response": response  # 保留原始返回
            }
        except (json.JSONDecodeError, ValueError, KeyError):  # JSON解析失败或字段缺失
            return {
                "result": False,  # 默认与业务无关
                "confidence": 0.0,  # 置信度归零
                "raw_response": response  # 保留原始返回
            }


class SarcasmRuleEngine:
    """反讽硬编码规则引擎（MVP阶段）"""
    
    SARCASM_PATTERNS = [
        r'(可不是嘛|真行啊|谢谢啊|可真是|太棒了|真是绝了).*[！!？?]',
        r'(这么厉害|这么牛|好厉害|真厉害).*[！!？?]',
    ]
    
    def __init__(self):
        self.patterns = [re.compile(p) for p in self.SARCASM_PATTERNS]
    
    def match(self, text: str, prob_dict: Optional[dict] = None) -> bool:
        """检测是否为反讽。返回True=反讽，False=非反讽"""
        for pattern in self.patterns:
            if pattern.search(text):
                return True
        return False


if __name__ == "__main__":
    # 测试 Mock 类
    print("Testing Mock classifiers...")

    sarcasm_cls = SarcasmClassifier(mock_mode=True)  # 创建反讽分类器实例（Mock模式）
    biz_checker = BizRelevanceChecker(mock_mode=True)  # 创建主体验证器实例（Mock模式）

    # 测试案例1：反讽文本
    text1 = "这服务真是绝了，给你们点赞👍"  # 反讽测试文本
    prob_dict1 = {
        "emotion": {"angry": 0.7, "neutral": 0.2, "sad": 0.1},  # 愤怒情绪概率最高
        "intent": {"观点-赞扬": 0.8, "资讯-分享": 0.2}  # 赞扬意图，与愤怒冲突
    }
    result1 = sarcasm_cls.predict(text1, context={"prob_dict": prob_dict1})  # 执行反讽预测
    print(f"Sarcasm test 1: {result1}")

    # 测试案例2：业务相关文本
    text2 = "你们公司这个产品太烂了，根本用不了"  # 业务相关测试文本
    result2 = biz_checker.predict(text2)  # 执行主体验证预测
    print(f"Biz relevance test 1: {result2}")

    print("✅ Mock classifiers ready!")
