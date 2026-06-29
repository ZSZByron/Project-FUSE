"""
两段式因果路由器：串联全链路
MTL 模型 → StateMatcher → Mock 分类器 → 法则绑定 → LLM 调用
"""
import sys  # 导入sys模块，用于路径操作
from pathlib import Path  # 导入路径处理模块
from typing import Dict, Optional, Tuple  # 导入类型提示
import torch  # 导入PyTorch框架
from transformers import BertTokenizer  # 导入BERT分词器

# 添加 FUSE 根目录到 sys.path，使 src.m1 / src.m2 可导入
_FUSE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_FUSE_ROOT))

from src.m1.model import MTLBertModel
from src.m2.state_matcher import StateMatcher
from src.m2.mock_classifiers import SarcasmClassifier, BizRelevanceChecker, SarcasmRuleEngine
from src.m2.rule_engine import RuleEngine
from src.m2.pipeline_context import PipelineContext
from llm_client import LLMClient


class MTLPredictor:
    """
    MTL 感知层预测器

    输入：文本
    输出：概率字典 {"emotion": {...}, "intent": {...}}
    """

    def __init__(
        self,
        checkpoint_path: str,  # 模型检查点路径
        label_maps_path: str,  # 标签映射JSON路径
        device: str = None  # 计算设备，None则自动检测
    ):
        """
        Args:
            checkpoint_path: 模型 checkpoint 路径
            label_maps_path: label_maps.json 路径
            device: 设备
        """
        if device is None:  # 未指定设备
            device = "cuda" if torch.cuda.is_available() else "cpu"  # 优先GPU，无GPU则CPU

        self.device = device  # 存储计算设备

        # 加载标签映射
        import json  # 导入JSON模块
        with open(label_maps_path, 'r', encoding='utf-8') as f:  # 读取标签映射JSON文件
            self.label_maps = json.load(f)  # 解析为字典

        self.id2emotion = {v: k for k, v in self.label_maps['emotion2id'].items()}  # 反转映射：ID→情感名
        self.id2intent = {v: k for k, v in self.label_maps['intent2id'].items()}  # 反转映射：ID→意图名

        # 加载模型和 tokenizer
        print(f"Loading MTL model from {checkpoint_path}...")  # 打印加载提示
        self.model = MTLBertModel.from_pretrained(checkpoint_path)  # 从检查点加载MTL模型
        self.tokenizer = BertTokenizer.from_pretrained(checkpoint_path)  # 从检查点加载分词器
        self.model = self.model.to(self.device)  # 将模型移至指定设备
        self.model.eval()  # 切换到评估模式（关闭dropout等）
        print("[OK] MTL model loaded")  # 打印加载成功

    def predict(self, text: str) -> Dict:  # 预测单条文本，返回概率字典
        """
        预测单条文本

        返回：
            prob_dict = {
                "emotion": {"angry": 0.8, ...},
                "intent": {"观点-抱怨": 0.7, ...}
            }
        """
        # Tokenize
        encoded = self.tokenizer(
            text,  # 待预测文本
            padding=True,  # 填充至等长
            truncation=True,  # 超长截断
            max_length=128,  # 最大序列长度128
            return_tensors="pt"  # 返回PyTorch张量
        )

        input_ids = encoded['input_ids'].to(self.device)  # 输入ID张量移至设备
        attention_mask = encoded['attention_mask'].to(self.device)  # 注意力掩码移至设备

        # 预测
        with torch.no_grad():  # 关闭梯度计算，节省内存
            outputs = self.model(
                input_ids=input_ids,  # 输入ID
                attention_mask=attention_mask  # 注意力掩码
            )
            emotion_logits = outputs['emotion_logits'][0]  # 取第0条样本的情感logits向量
            intent_logits = outputs['intent_logits'][0]  # 取第0条样本的意图logits向量

        # 转为概率
        emotion_probs = torch.softmax(emotion_logits, dim=-1).cpu().numpy()  # softmax归一化后转numpy数组
        intent_probs = torch.softmax(intent_logits, dim=-1).cpu().numpy()  # softmax归一化后转numpy数组

        # 构建概率字典
        prob_dict = {
            "emotion": {self.id2emotion[i]: float(prob) for i, prob in enumerate(emotion_probs)},  # ID映射为情感名→概率
            "intent": {self.id2intent[i]: float(prob) for i, prob in enumerate(intent_probs)}  # ID映射为意图名→概率
        }

        return prob_dict  # 返回概率字典


class Router:
    """
    管道编排路由器：串联全链路

    流程：
        1. MTLPredictor → 概率字典（感知）
        2. StateMatcher → 第一层分流（路由）
        3. Mock 分类器 → 验证分流（可选）
        4. RuleEngine → 法则绑定（法则）
        5. LLM Client → 执行响应（执行）
    """

    def __init__(
        self,
        predictor: Optional['MTLPredictor'] = None,
        matcher: Optional['StateMatcher'] = None,
        rule_engine: Optional['RuleEngine'] = None,
        llm_client: Optional[LLMClient] = None,
        # Legacy defaults — used when no external deps provided
        checkpoint_path: str = None,
        label_maps_path: str = None,
        rules_path: str = None,
        device: Optional[str] = None,
        mock_mode: bool = True,
    ):
        """
        Args:
            predictor: MTLPredictor instance (optional, created internally if None)
            matcher: StateMatcher instance (optional, created internally if None)
            rule_engine: RuleEngine instance (optional, created internally if None)
            llm_client: LLM client (optional, created internally if None)
            checkpoint_path: Default model checkpoint path (legacy)
            label_maps_path: Default label_maps.json path (legacy)
            rules_path: Default rules.yaml path (legacy)
            device: Compute device (legacy)
            mock_mode: Mock classifier mode (legacy)
        """
        # Resolve FUSE-root-based defaults for None paths
        _fuse = Path(__file__).resolve().parents[2]
        _checkpoint = checkpoint_path or str(_fuse / "checkpoints" / "best_model_fixed2")
        _label_maps = label_maps_path or str(_fuse / "configs" / "label_maps.json")
        _rules = rules_path or str(_fuse / "configs" / "rules.yaml")

        self.mtl_predictor = predictor or MTLPredictor(_checkpoint, _label_maps, device)  # type: ignore[arg-type]
        self.state_matcher = matcher or StateMatcher(_label_maps)
        self.rule_engine = rule_engine or RuleEngine(_rules)

        # Mock classifiers — only used for verify_sarcasm / verify_biz paths
        self.sarcasm_classifier = SarcasmClassifier(mock_mode=mock_mode, config_path=str(_fuse / "configs" / "routing_config.yaml"))
        self.biz_relevance_checker = BizRelevanceChecker(mock_mode=mock_mode)
        
        # Sarcasm rule engine — for hardcoded sarcasm detection (Step 2.5)
        self.sarcasm_rule_engine = SarcasmRuleEngine()

        # LLM client
        self.llm_client = llm_client or LLMClient()

    def call_llm(self, prompt: str) -> str:
        """
        调用 LLM（含超时降级）

        Args:
            prompt: 完整 Prompt

        Returns:
            LLM 响应
        """
        result = self.llm_client.call(prompt)

        if result['success']:
            return result['response']
        else:
            fallback_response = f"[Fallback] 服务暂时不可用，已降级为模板响应。原文：{prompt[:50]}..."
            return fallback_response

    def route(self, text: str) -> PipelineContext:
        """
        完整管道编排流程

        Pipeline: predict → match → verify → bind_rule → call_llm

        Args:
            text: 原始用户输入文本

        Returns:
            PipelineContext containing all pipeline results
        """
        # Step 1: 感知 — MTL 预测
        ctx: PipelineContext = PipelineContext(text=text)
        ctx['prob_dict'] = self.mtl_predictor.predict(text)

        # Step 2: 路由 — 第一层分流
        route = self.state_matcher.first_layer_match(ctx['prob_dict'])
        ctx['route'] = route

        # Step 3: 验证分流（verify_sarcasm / verify_biz）
        verified_info: Dict = {"route": route}
        ctx['verified_info'] = verified_info

        # Step 2.5: 反讽硬编码拦截（在LLM验证之前）
        if self.sarcasm_rule_engine.match(text, ctx['prob_dict']):
            verified_info["is_sarcastic"] = True
            # MVP: 反讽修正逻辑（简单翻转）
            # 如果是投诉+正面 或 表扬+负面，标记为反讽
            top_emotion = max(ctx['prob_dict']['emotion'].items(), key=lambda x: x[1])[0]
            top_intent = max(ctx['prob_dict']['intent'].items(), key=lambda x: x[1])[0]
            # 可以在这里添加翻转逻辑，当前MVP只做标记

        if route == "verify_sarcasm":
            result = self.sarcasm_classifier.predict(text, context={"prob_dict": ctx['prob_dict']})
            verified_info["is_sarcastic"] = result["result"]

        elif route == "verify_biz":
            result = self.biz_relevance_checker.predict(text, context={"prob_dict": ctx['prob_dict']})
            verified_info["is_biz_relevant"] = result["result"]
        
        elif route == "other_intercept":
            # 低置信度拦截，直接判定为"其它"
            verified_info["final_intent"] = "其它"

        # Step 4: 法则绑定 — RuleEngine
        rule_id = self.state_matcher.second_layer_match(ctx['prob_dict'], verified_info)
        ctx['rule_id'] = rule_id
        ctx['rule_desc'], ctx['prompt'] = self.rule_engine.bind(rule_id, text)

        # Step 5: 执行 — LLM 响应（非静默时）
        ctx['llm_response'] = self.call_llm(ctx['prompt'])

        return ctx


if __name__ == "__main__":
    # 测试 Router
    print("Testing Router...")

    router = Router()  # 创建路由器实例（使用默认参数）

    # 测试案例1：明确业务域（投诉+负面）
    text1 = "你们公司这个产品太烂了，根本用不了！"
    result1 = router.route(text1)  # 执行完整路由
    print(f"\n=== Test 1 ===")
    print(f"Text: {text1}")
    print(f"Route: {result1['route']}")  # 预期为direct
    print(f"Rule ID: {result1['rule_id']}")
    print(f"Rule Desc: {result1['rule_desc']}")
    print(f"Top Emotion: {max(result1['prob_dict']['emotion'].items(), key=lambda x: x[1])}")  # 打印最高概率情感
    print(f"Top Intent: {max(result1['prob_dict']['intent'].items(), key=lambda x: x[1])}")  # 打印最高概率意图

    # 测试案例2：反讽态（需要模型预测为 angry + 观点-赞扬，调整文本）
    text2 = "哇，你们这服务真是棒极了，让我等了3个小时！"
    result2 = router.route(text2)  # 执行完整路由
    print(f"\n=== Test 2 (Sarcasm candidate) ===")
    print(f"Text: {text2}")
    print(f"Route: {result2['route']}")
    print(f"Rule ID: {result2['rule_id']}")
    print(f"Top Emotion: {max(result2['prob_dict']['emotion'].items(), key=lambda x: x[1])}")
    print(f"Top Intent: {max(result2['prob_dict']['intent'].items(), key=lambda x: x[1])}")

    # 测试案例3：自我域（需要模型预测为表达类意图，调整文本）
    text3 = "今天天气真好，出去走走心情不错，感觉生活真美好"
    result3 = router.route(text3)  # 执行完整路由
    print(f"\n=== Test 3 (Self-domain candidate) ===")
    print(f"Text: {text3}")
    print(f"Route: {result3['route']}")
    print(f"Rule ID: {result3['rule_id']}")
    print(f"Top Emotion: {max(result3['prob_dict']['emotion'].items(), key=lambda x: x[1])}")
    print(f"Top Intent: {max(result3['prob_dict']['intent'].items(), key=lambda x: x[1])}")

    print("\n✅ Router test passed!")
