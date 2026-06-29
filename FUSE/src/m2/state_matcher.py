"""
两段式状态匹配器：从概率字典到确定性法则绑定
"""
import json
import yaml
from typing import Dict, Tuple, Optional, Set, List
from pathlib import Path
from dataclasses import dataclass


@dataclass
class RoutingConfig:
    """路由配置数据类：从YAML加载阈值和冲突对"""
    confidence_threshold: float
    combined_threshold: float
    other_threshold: float
    sarcasm_conflicts: Set[Tuple[str, str]]
    high_risk_fuzzy: Set[Tuple[str, str]]
    self_domain_intents: Set[str]

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'RoutingConfig':
        """从YAML文件加载配置"""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        # 转换conflict_pairs从list到set of tuples
        sarcasm_conflicts = set(tuple(pair) for pair in data['conflict_pairs']['sarcasm'])
        high_risk_fuzzy = set(tuple(pair) for pair in data['conflict_pairs']['high_risk_fuzzy'])

        return cls(
            confidence_threshold=data['thresholds']['confidence'],
            combined_threshold=data['thresholds']['combined'],
            other_threshold=data['thresholds']['other_threshold'],
            sarcasm_conflicts=sarcasm_conflicts,
            high_risk_fuzzy=high_risk_fuzzy,
            self_domain_intents=set(data['self_domain_intents'])
        )


class StateMatcher:
    """
    两段式因果路由器：概率字典 → 第一层模糊消解拦截 → 第二层确定性法则绑定

    核心思想：
        - MTL 模型输出概率字典（非确定性）
        - 第一层：模糊消解拦截，识别高危态打入验证
        - 第二层：确定性映射，绑定具体法则编号
    """

    def __init__(self, label_maps_path: str, routing_config_path: Optional[str] = None):
        """
        Args:
            label_maps_path: label_maps.json 路径
            routing_config_path: routing_config.yaml 路径（可选，默认为 "configs/routing_config.yaml"）
        """
        with open(label_maps_path, 'r', encoding='utf-8') as f:
            self.label_maps = json.load(f)

        # M1 now outputs coarse-grained emotions directly (正面/中性/负面)
        # No fine2coarse mapping needed for emotions
        self.fine2coarse_intent = self.label_maps['fine2coarse_intent']
        self.state_matrix = self.label_maps['state_matrix']

        self.coarse_intents = self.label_maps['coarse_intent_list']
        self.coarse_emotions = self.label_maps['coarse_emotion_list']

        if routing_config_path is None:
            label_maps_dir = Path(label_maps_path).parent
            routing_config_path = str(label_maps_dir / 'routing_config.yaml')

        self.routing_config = RoutingConfig.from_yaml(routing_config_path)

        self.SARCASM_CONFLICTS = self.routing_config.sarcasm_conflicts
        self.HIGH_RISK_FUZZY = self.routing_config.high_risk_fuzzy
        self.SELF_DOMAIN = self.routing_config.self_domain_intents
        self.CONFIDENCE_THRESHOLD = self.routing_config.confidence_threshold
        self.COMBINED_THRESHOLD = self.routing_config.combined_threshold
        self.OTHER_THRESHOLD = self.routing_config.other_threshold

    def first_layer_match(self, prob_dict: Dict) -> str:
        """
        第一层：模糊消解拦截

        输入：
            prob_dict = {
                "emotion": {"正面": 0.8, "中性": 0.2, "负面": 0.1},
                "intent": {"投诉": 0.7, "咨询": 0.1, "建议": 0.1, "表扬": 0.1}
            }

        返回：
            分流路径：
                - "direct"         → 明确业务域，直通第二层
                - "verify_biz"     → 高危模糊态，打入主体验证
                - "verify_sarcasm" → 冲突反讽态，打入反讽验证
                - "silent"         → 自我域，打入静默法则
                - "other_intercept" → 低置信度拦截，判定为"其它"
        """
        # 低置信度拦截：当最大粗粒度意图概率 < other_threshold 时，拦截为"其它"
        max_intent_prob = max(prob_dict["intent"].values())
        if max_intent_prob < self.OTHER_THRESHOLD:
            return "other_intercept"

        top_emotion = max(prob_dict["emotion"], key=prob_dict["emotion"].get)
        top_intent = max(prob_dict["intent"], key=prob_dict["intent"].get)

        if (top_emotion, top_intent) in self.SARCASM_CONFLICTS:
            return "verify_sarcasm"

        if (top_emotion, top_intent) in self.HIGH_RISK_FUZZY:
            return "verify_biz"

        # 自我域检查：在粗粒度模式下，模型不再输出"表达-XX"，所以此逻辑不再触发
        # 但保留结构以兼容数据类
        if top_intent in self.SELF_DOMAIN:
            return "silent"

        top_emotion_prob = prob_dict["emotion"][top_emotion]
        top_intent_prob = prob_dict["intent"][top_intent]

        if top_emotion_prob < self.CONFIDENCE_THRESHOLD:
            sorted_intents = sorted(prob_dict["intent"].items(), key=lambda x: x[1], reverse=True)
            top2_intents = [intent for intent, _ in sorted_intents[:2]]

            for intent in top2_intents:
                if (top_emotion, intent) in self.SARCASM_CONFLICTS:
                    return "verify_sarcasm"

        if top_intent_prob < self.CONFIDENCE_THRESHOLD:
            # 粗粒度模式下，top_intent 已经是粗粒度，直接检查是否为高意图
            if top_intent in ["投诉", "表扬"]:
                sorted_intents = sorted(prob_dict["intent"].items(), key=lambda x: x[1], reverse=True)
                top2_intents = [intent for intent, _ in sorted_intents[:2]]

                for intent in top2_intents:
                    if (top_emotion, intent) in self.HIGH_RISK_FUZZY:
                        return "verify_biz"

        if top_emotion_prob + top_intent_prob < self.COMBINED_THRESHOLD:
            return "verify_biz"

        return "direct"

    def second_layer_match(
        self,
        prob_dict: Dict,  # MTL模型输出的概率字典
        verified_info: Optional[Dict] = None  # 第一层验证结果（可选）
    ) -> int:  # 返回法则编号（整数）
        """
        第二层：确定性法则绑定

        输入：
            prob_dict: 原始概率字典
            verified_info: 第一层验证结果（可选）
                {
                    "is_biz_relevant": bool,  # 主体验证结果
                    "is_sarcastic": bool,      # 反讽验证结果
                    "route": str               # 第一层分流路径
                }

        返回：
            rule_id: 法则编号（0-14，对应5意图×3情感矩阵）
        """
        if verified_info is None:  # 如果没有验证结果
            verified_info = {}  # 初始化为空字典，避免后续get报错

        route = verified_info.get("route", "direct")  # 获取第一层分流路径，默认为direct
        is_sarcastic = verified_info.get("is_sarcastic", False)  # 获取反讽验证结果，默认非反讽
        is_biz_relevant = verified_info.get("is_biz_relevant", True)  # 获取主体验证结果，默认与业务相关

        # 获取最高概率的 emotion 和 intent
        top_emotion = max(prob_dict["emotion"], key=prob_dict["emotion"].get)  # 取概率最高的情感
        top_intent = max(prob_dict["intent"], key=prob_dict["intent"].get)  # 取概率最高的意图

        # 根据第一层结果，修正最终状态
        # M1 now outputs coarse emotions directly - use top_emotion as-is
        final_coarse_emotion = top_emotion  # 粗粒度情感直接使用
        # 粗粒度模式下，top_intent 已经是粗粒度，直接使用
        final_coarse_intent = top_intent  # 粗粒度意图直接使用，不再映射

        # 第一层修正逻辑
        if route == "other_intercept":  # 低置信度拦截
            # 直接判定为"其它"，不进入业务法则
            final_coarse_intent = "其它"
            final_coarse_emotion = "中性"  # 低置信度时，情感也归为中性

        elif route == "verify_sarcasm":  # 如果第一层判定为反讽验证通道
            # 反讽验证：如果确认为反讽，反转情感
            if is_sarcastic:  # 反讽验证器确认是反讽
                # 负面→正面，正面→负面
                if final_coarse_emotion == "负面":  # 原本识别为负面情感
                    final_coarse_emotion = "正面"  # 反讽翻转：负面→正面
                elif final_coarse_emotion == "正面":  # 原本识别为正面情感
                    final_coarse_emotion = "负面"  # 反讽翻转：正面→负面

        elif route == "verify_biz":  # 如果第一层判定为主体验证通道
            # 主体验证：如果与业务无关，打入"其它"
            if not is_biz_relevant:  # 主体验证器判定与业务无关
                final_coarse_intent = "其它"  # 意图修正为"其它"，不进入业务法则

        elif route == "silent":  # 如果第一层判定为自我域
            # 自我域：强制使用"静默法则"，情感保持中性
            final_coarse_intent = "其它"  # 意图修正为"其它"
            final_coarse_emotion = "中性"  # 情感修正为"中性"

        # 映射到 state_id
        state_key = f"{final_coarse_intent},{final_coarse_emotion}"  # 拼接状态键：粗意图,粗情感
        rule_id = self.state_matrix.get(state_key, 14)  # 从状态矩阵查找法则编号，默认14（其它,中性）

        return rule_id  # 返回法则编号

    def match(self, prob_dict: Dict, verified_info: Optional[Dict] = None) -> Tuple[str, int]:  # 完整匹配方法
        """
        完整的两段式匹配流程

        返回：
            (route, rule_id): 分流路径和最终法则编号
        """
        route = self.first_layer_match(prob_dict)  # 执行第一层模糊消解，得到分流路径
        rule_id = self.second_layer_match(prob_dict, verified_info or {"route": route})  # 执行第二层法则绑定
        return route, rule_id  # 返回分流路径和法则编号的元组


if __name__ == "__main__":
    # 测试 StateMatcher (粗粒度模式)
    print("Testing StateMatcher (coarse-grained)...")

    matcher = StateMatcher("configs/label_maps.json")  # 创建匹配器实例，加载标签映射

    # 测试案例1：明确业务域（负面 + 投诉）
    prob_dict1 = {
        "emotion": {"负面": 0.8, "中性": 0.1, "正面": 0.1},  # 负面情绪概率最高
        "intent": {"投诉": 0.7, "咨询": 0.2, "建议": 0.1}  # 投诉意图概率最高
    }
    route1, rule_id1 = matcher.match(prob_dict1)  # 执行两段式匹配
    print(f"Test 1 - Direct: route={route1}, rule_id={rule_id1}")
    assert route1 == "direct"  # 断言：应为直通路径
    assert rule_id1 == 2  # 投诉,负面

    # 测试案例2：冲突反讽态（负面 + 表扬）
    prob_dict2 = {
        "emotion": {"负面": 0.7, "中性": 0.2, "正面": 0.1},  # 负面情绪
        "intent": {"表扬": 0.6, "咨询": 0.3, "投诉": 0.1}  # 表扬意图，与负面冲突
    }
    route2, rule_id2 = matcher.match(prob_dict2)  # 执行两段式匹配
    print(f"Test 2 - Sarcasm: route={route2}, rule_id={rule_id2}")
    assert route2 == "verify_sarcasm"  # 断言：应进入反讽验证

    # 测试案例3：高危模糊态（中性 + 投诉）
    prob_dict3 = {
        "emotion": {"中性": 0.6, "负面": 0.2, "正面": 0.2},  # 中性情感
        "intent": {"投诉": 0.7, "咨询": 0.2, "建议": 0.1}  # 投诉意图
    }
    route3, rule_id3 = matcher.match(prob_dict3)  # 执行两段式匹配
    print(f"Test 3 - Biz verify: route={route3}, rule_id={rule_id3}")
    assert route3 == "verify_biz"  # 断言：应进入主体验证

    # 测试案例4：低置信度拦截
    prob_dict4 = {
        "emotion": {"中性": 0.4, "负面": 0.3, "正面": 0.3},  # 所有情绪概率较低
        "intent": {"投诉": 0.35, "咨询": 0.3, "建议": 0.35}  # 所有意图概率低于other_threshold
    }
    route4, rule_id4 = matcher.match(prob_dict4)  # 执行两段式匹配
    print(f"Test 4 - Other intercept: route={route4}, rule_id={rule_id4}")
    assert route4 == "other_intercept"  # 断言：应进入其它拦截

    print("[PASS] All tests passed!")
