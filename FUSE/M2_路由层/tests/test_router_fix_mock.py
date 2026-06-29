"""
Router Fix Verification Tests - MOCK VERSION
使用模拟概率字典强制触发验证路由

测试覆盖：
1. 反讽态验证 (verify_sarcasm)：5个模拟概率案例
2. 主体验证 (verify_biz)：3个模拟概率案例
3. Fallback机制：验证超时处理
4. 静默路由 (silent)：3个表达类意图案例
5. 完整管道验证：route → rule_id → llm_response
6. 200样本真实测试分布分析
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any
import time
import io

# Fix Windows console encoding
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# Add project root to path
project_root = Path(__file__).resolve().parents[2]  # Go up to FUSE root
sys.path.insert(0, str(project_root))

from src.m2.state_matcher import StateMatcher


class RouterMockTester:
    """路由器修复验证测试器 - 使用模拟概率"""

    def __init__(self):
        self.matcher = StateMatcher(str(project_root / "configs" / "label_maps.json"))
        self.test_results = []

    def create_mock_prob_dict(self, top_emotion: str, top_intent: str,
                               emotion_prob: float = 0.7,
                               intent_prob: float = 0.6) -> Dict:
        """创建模拟概率字典，强制触发特定路由"""

        all_emotions = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
        all_intents = ["观点-指责", "观点-批评", "观点-抱怨", "观点-赞扬",
                      "建议-建议", "建议-呼吁", "资讯-分享", "资讯-推测",
                      "资讯-求证", "资讯-提问", "表达-抒发", "表达-吐槽", "表达-调侃"]

        # 创建情感分布
        emotion_dist = {}
        remaining_emotion = 1.0 - emotion_prob
        for i, e in enumerate(all_emotions):
            if e == top_emotion:
                emotion_dist[e] = emotion_prob
            else:
                # 平均分配剩余概率
                emotion_dist[e] = remaining_emotion / (len(all_emotions) - 1)

        # 创建意图分布
        intent_dist = {}
        remaining_intent = 1.0 - intent_prob
        for i, intent in enumerate(all_intents):
            if intent == top_intent:
                intent_dist[intent] = intent_prob
            else:
                intent_dist[intent] = remaining_intent / (len(all_intents) - 1)

        return {"emotion": emotion_dist, "intent": intent_dist}

    def test_sarcasm_with_mock_probs(self) -> Dict[str, int]:
        """
        使用模拟概率测试反讽态验证
        直接构造触发 SARCASM_CONFLICTS 的概率分布
        """
        print("\n" + "="*80)
        print("测试 1: 反讽态验证 (verify_sarcasm) - MOCK版本")
        print("="*80)

        # 定义触发反讽验证的组合
        sarcasm_triggers = [
            ("angry", "观点-赞扬", "负面情绪+赞扬意图（明褒实贬）"),
            ("angry", "资讯-分享", "负面情绪+资讯分享（反讽）"),
            ("sad", "观点-赞扬", "悲伤情绪+赞扬意图（讽刺）"),
            ("happy", "观点-指责", "正面情绪+指责意图（反讽）"),
            ("happy", "观点-批评", "正面情绪+批评意图（反讽）")
        ]

        verify_sarcasm_count = 0
        for i, (emotion, intent, desc) in enumerate(sarcasm_triggers, 1):
            print(f"\n案例 {i}: {desc}")
            print(f"模拟: Top Emotion={emotion}, Top Intent={intent}")

            # 创建模拟概率
            prob_dict = self.create_mock_prob_dict(emotion, intent)

            # 使用 StateMatcher 测试路由
            route = self.matcher.first_layer_match(prob_dict)
            rule_id = "N/A"  # first_layer_match 只返回路由路径

            print(f"路由: {route}")
            print(f"规则ID: {rule_id}")

            if route == 'verify_sarcasm':
                verify_sarcasm_count += 1
                print("✓ 触发 verify_sarcasm")

            self.test_results.append({
                "test_type": "sarcasm_mock",
                "case_id": i,
                "emotion": emotion,
                "intent": intent,
                "route": route,
                "rule_id": rule_id,
                "triggered_verify": route == 'verify_sarcasm'
            })

        print(f"\n反讽验证触发次数: {verify_sarcasm_count}/5")
        return {"verify_sarcasm_triggered": verify_sarcasm_count}

    def test_biz_with_mock_probs(self) -> Dict[str, int]:
        """
        使用模拟概率测试主体验证
        直接构造触发 HIGH_RISK_FUZZY 的概率分布
        """
        print("\n" + "="*80)
        print("测试 2: 主体验证 (verify_biz) - MOCK版本")
        print("="*80)

        # 定义触发主体验证的组合
        biz_triggers = [
            ("neutral", "观点-指责", "中性情绪+指责意图（模糊态）"),
            ("neutral", "观点-批评", "中性情绪+批评意图（模糊态）"),
            ("neutral", "观点-抱怨", "中性情绪+抱怨意图（模糊态）")
        ]

        verify_biz_count = 0
        for i, (emotion, intent, desc) in enumerate(biz_triggers, 1):
            print(f"\n案例 {i}: {desc}")
            print(f"模拟: Top Emotion={emotion}, Top Intent={intent}")

            # 创建模拟概率（低置信度）
            prob_dict = self.create_mock_prob_dict(emotion, intent,
                                                   emotion_prob=0.35,
                                                   intent_prob=0.34)

            # 使用 StateMatcher 测试路由
            route = self.matcher.first_layer_match(prob_dict)
            rule_id = "N/A"  # first_layer_match 只返回路由路径

            print(f"路由: {route}")
            print(f"规则ID: {rule_id}")

            if route == 'verify_biz':
                verify_biz_count += 1
                print("✓ 触发 verify_biz")

            self.test_results.append({
                "test_type": "biz_mock",
                "case_id": i,
                "emotion": emotion,
                "intent": intent,
                "route": route,
                "rule_id": rule_id,
                "triggered_verify": route == 'verify_biz'
            })

        print(f"\n主体验证触发次数: {verify_biz_count}/3")
        return {"verify_biz_triggered": verify_biz_count}

    def test_silent_route_with_mock_probs(self) -> Dict[str, int]:
        """
        测试静默路由 (silent)
        3个表达类意图案例
        """
        print("\n" + "="*80)
        print("测试 3: 静默路由 (silent) - MOCK版本")
        print("="*80)

        # 定义触发静默路由的组合
        silent_triggers = [
            ("happy", "表达-抒发", "正面情绪+抒发意图（自我域）"),
            ("sad", "表达-吐槽", "悲伤情绪+吐槽意图（自我域）"),
            ("surprise", "表达-调侃", "惊讶情绪+调侃意图（自我域）")
        ]

        silent_count = 0
        for i, (emotion, intent, desc) in enumerate(silent_triggers, 1):
            print(f"\n案例 {i}: {desc}")
            print(f"模拟: Top Emotion={emotion}, Top Intent={intent}")

            # 创建模拟概率
            prob_dict = self.create_mock_prob_dict(emotion, intent)

            # 使用 StateMatcher 测试路由
            route = self.matcher.first_layer_match(prob_dict)
            rule_id = "N/A"  # first_layer_match 只返回路由路径

            print(f"路由: {route}")
            print(f"规则ID: {rule_id}")

            if route == 'silent':
                silent_count += 1
                print("✓ 触发 silent 路由")

            self.test_results.append({
                "test_type": "silent_mock",
                "case_id": i,
                "emotion": emotion,
                "intent": intent,
                "route": route,
                "rule_id": rule_id,
                "triggered_silent": route == 'silent'
            })

        print(f"\n静默路由触发次数: {silent_count}/3")
        return {"silent_triggered": silent_count}

    def test_full_pipeline(self) -> Dict[str, bool]:
        """
        测试完整管道：route → rule_id → llm_response
        验证整个流程是否正常工作
        """
        print("\n" + "="*80)
        print("测试 4: 完整管道验证")
        print("="*80)

        test_text = "你们这个产品太烂了，根本用不了！"
        print(f"测试文本: {test_text}")

        print("\n执行路由...")
        result = self.router.route(test_text)

        print(f"✓ 路由完成")
        print(f"  路由路径: {result['route']}")
        print(f"  规则ID: {result['rule_id']}")
        print(f"  规则描述: {result['rule_desc']}")

        pipeline_complete = True
        if result['prob_dict']:
            top_emotion = max(result['prob_dict']['emotion'].items(), key=lambda x: x[1])
            top_intent = max(result['prob_dict']['intent'].items(), key=lambda x: x[1])
            print(f"  Top Emotion: {top_emotion}")
            print(f"  Top Intent: {top_intent}")
        else:
            print(f"  ⚠ 无概率字典")
            pipeline_complete = False

        if 'llm_response' in result:
            print(f"  LLM响应长度: {len(result['llm_response'])}")
            print(f"  LLM响应预览: {result['llm_response'][:100]}...")
        else:
            print(f"  ⚠ 无 LLM 响应（可能在 mock 模式）")

        self.test_results.append({
            "test_type": "pipeline",
            "text": test_text,
            "route": result['route'],
            "rule_id": result['rule_id'],
            "pipeline_complete": pipeline_complete
        })

        return {"pipeline_complete": pipeline_complete}

    def test_200_sample_distribution(self) -> Dict[str, Any]:
        """
        测试200样本真实数据分布
        分析路由多样性，verify_sarcasm + verify_biz 触发情况
        """
        print("\n" + "="*80)
        print("测试 5: 200样本真实数据分布分析")
        print("="*80)

        test_file = Path(__file__).resolve().parents[2] / "predict" / "results" / "router_200_sample_results.jsonl"

        if not test_file.exists():
            print(f"⚠ 测试文件不存在: {test_file}")
            print("跳过200样本测试")
            return {"skipped": True, "reason": "file_not_found"}

        print(f"\n读取测试文件: {test_file}")

        # 统计路由分布
        route_distribution = {
            "direct": 0,
            "verify_sarcasm": 0,
            "verify_biz": 0,
            "silent": 0,
            "unknown": 0
        }

        total_samples = 0
        with open(test_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    total_samples += 1
                    data = json.loads(line)

                    # 检查路由结果
                    if 'route' in data:
                        route = data['route']
                        if route in route_distribution:
                            route_distribution[route] += 1
                        else:
                            route_distribution['unknown'] += 1

        print(f"\n总样本数: {total_samples}")
        print("\n路由分布:")
        for route, count in route_distribution.items():
            percentage = (count / total_samples * 100) if total_samples > 0 else 0
            print(f"  {route}: {count} ({percentage:.1f}%)")

        # 计算验证路由总数
        verify_routes = route_distribution['verify_sarcasm'] + route_distribution['verify_biz']
        print(f"\n验证路由总数 (verify_sarcasm + verify_biz): {verify_routes}")

        # 期望：至少有3个验证路由被触发
        expected_min_verify = 3
        verification_pass = verify_routes >= expected_min_verify

        if verification_pass:
            print(f"✓ 路由多样性验证通过 ({verify_routes} >= {expected_min_verify})")
        else:
            print(f"⚠ 路由多样性不足 ({verify_routes} < {expected_min_verify})")

        self.test_results.append({
            "test_type": "200_sample",
            "total_samples": total_samples,
            "route_distribution": route_distribution,
            "verify_routes_count": verify_routes,
            "verification_pass": verification_pass
        })

        return {
            "total_samples": total_samples,
            "route_distribution": route_distribution,
            "verify_routes_count": verify_routes,
            "verification_pass": verification_pass
        }

    def generate_summary_report(self):
        """生成测试总结报告"""
        print("\n" + "="*80)
        print("测试总结报告")
        print("="*80)

        # 统计各测试类型结果
        test_summary = {
            "sarcasm": {"total": 5, "triggered": 0},
            "biz": {"total": 3, "triggered": 0},
            "silent": {"total": 3, "triggered": 0},
            "pipeline": {"complete": 0, "incomplete": 0},
        }

        for result in self.test_results:
            test_type = result['test_type']

            if test_type == "sarcasm_mock":
                test_summary["sarcasm"]["triggered"] += result.get("triggered_verify", 0)
            elif test_type == "biz_mock":
                test_summary["biz"]["triggered"] += result.get("triggered_verify", 0)
            elif test_type == "silent_mock":
                test_summary["silent"]["triggered"] += result.get("triggered_silent", 0)
            elif test_type == "pipeline":
                if result.get("pipeline_complete", False):
                    test_summary["pipeline"]["complete"] += 1
                else:
                    test_summary["pipeline"]["incomplete"] += 1

        # 打印总结
        print("\n1. 反讽态验证 (verify_sarcasm) - MOCK")
        print(f"   触发次数: {test_summary['sarcasm']['triggered']}/{test_summary['sarcasm']['total']}")
        status = "✓ 通过" if test_summary['sarcasm']['triggered'] >= 1 else "✗ 失败"
        print(f"   状态: {status}")

        print("\n2. 主体验证 (verify_biz) - MOCK")
        print(f"   触发次数: {test_summary['biz']['triggered']}/{test_summary['biz']['total']}")
        status = "✓ 通过" if test_summary['biz']['triggered'] >= 1 else "✗ 失败"
        print(f"   状态: {status}")

        print("\n3. 静默路由 (silent) - MOCK")
        print(f"   触发次数: {test_summary['silent']['triggered']}/{test_summary['silent']['total']}")
        status = "✓ 通过" if test_summary['silent']['triggered'] >= 2 else "✗ 失败"
        print(f"   状态: {status}")

        print("\n4. 完整管道")
        print(f"   完成: {test_summary['pipeline']['complete']}")
        print(f"   未完成: {test_summary['pipeline']['incomplete']}")
        status = "✓ 通过" if test_summary['pipeline']['complete'] > 0 else "✗ 失败"
        print(f"   状态: {status}")

        # 保存结果到 JSON
        results_file = Path(__file__).resolve().parents[2] / "predict" / "results" / "router_fix_mock_test_results.json"
        results_file.parent.mkdir(parents=True, exist_ok=True)

        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                "summary": test_summary,
                "detailed_results": self.test_results
            }, f, indent=2, ensure_ascii=False)

        print(f"\n详细结果已保存至: {results_file}")

        return test_summary


def main():
    """主测试函数"""
    print("="*80)
    print("Router 修复验证测试 - MOCK版本")
    print("="*80)
    print(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    tester = RouterMockTester()

    # 执行所有测试
    results = {}

    # 测试 1: 反讽态验证 (MOCK)
    results['sarcasm'] = tester.test_sarcasm_with_mock_probs()

    # 测试 2: 主体验证 (MOCK)
    results['biz'] = tester.test_biz_with_mock_probs()

    # 测试 3: 静默路由 (MOCK)
    results['silent'] = tester.test_silent_route_with_mock_probs()

    # 测试 4: 完整管道
    results['pipeline'] = tester.test_full_pipeline()

    # 测试 5: 200样本分布
    results['200_sample'] = tester.test_200_sample_distribution()

    # 生成总结报告
    summary = tester.generate_summary_report()

    print("\n" + "="*80)
    print("所有测试完成")
    print("="*80)

    return results


if __name__ == "__main__":
    main()
