"""
Router 修复验证测试：合成测试用例 + 端到端路由验证

测试覆盖：
1. 反讽态验证 (verify_sarcasm)：5个合成案例
2. 主体验证 (verify_biz)：3个合成案例
3. Fallback机制：1个超时案例
4. 静默路由 (silent)：3个表达类意图案例
5. 完整管道验证：route → rule_id → llm_response
6. 200样本真实测试分布分析

预期结果：
- 反讽案例触发 verify_sarcasm ≥ 1次
- Fallback显示 "[Fallback]" 标记
- 200样本测试显示路由多样性提升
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
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from router import Router


class RouterFixTester:
    """路由器修复验证测试器"""

    def __init__(self):
        self.router = Router()
        self.test_results = []

    def test_sarcasm_cases(self) -> Dict[str, int]:
        """
        测试反讽态验证
        设计5个合成中文反讽文本，触发 SARCASM_CONFLICTS 组合

        SARCASM_CONFLICTS 模式（After Task 2: coarse-grained）：
        - ("angry", "表扬") - 负面情绪 + 表扬意图
        - ("angry", "咨询")
        - ("sad", "表扬")
        - ("happy", "投诉") - 正面情绪 + 投诉意图
        - ("happy", "建议")
        """
        print("\n" + "="*80)
        print("测试 1: 反讽态验证 (verify_sarcasm)")
        print("="*80)

        sarcasm_cases = [
            # Case 1: angry + 表扬
            {
                "text": "这服务真是绝了，给你们点赞👍",
                "expected_route": "verify_sarcasm",
                "description": "angry情绪 + 表扬意图（明褒实贬）"
            },
            # Case 2: angry + 咨询
            {
                "text": "哇，你们这效率真是高得惊人，等了3小时才回复！",
                "expected_route": "verify_sarcasm",
                "description": "angry情绪 + 咨询（反讽）"
            },
            # Case 3: sad + 表扬
            {
                "text": "真是感谢你们的帮忙，让我白白等了一整天，太感人了",
                "expected_route": "verify_sarcasm",
                "description": "sad情绪 + 表扬意图（讽刺）"
            },
            # Case 4: happy + 投诉
            {
                "text": "哈哈，你们这产品真是太棒了，居然连基本功能都没有！",
                "expected_route": "verify_sarcasm",
                "description": "happy情绪 + 投诉意图（反讽）"
            },
            # Case 5: happy + 建议
            {
                "text": "太开心了，你们这客服真是太专业了，连问题都听不懂！",
                "expected_route": "verify_sarcasm",
                "description": "happy情绪 + 建议意图（反讽）"
            }
        ]

        verify_sarcasm_count = 0
        for i, case in enumerate(sarcasm_cases, 1):
            print(f"\n案例 {i}: {case['description']}")
            print(f"文本: {case['text']}")

            result = self.router.route(case['text'])

            print(f"路由: {result['route']}")
            print(f"规则ID: {result['rule_id']}")
            print(f"规则描述: {result['rule_desc']}")

            if result['prob_dict']:
                top_emotion = max(result['prob_dict']['emotion'].items(), key=lambda x: x[1])
                top_intent = max(result['prob_dict']['intent'].items(), key=lambda x: x[1])
                print(f"Top Emotion: {top_emotion}")
                print(f"Top Intent: {top_intent}")

            if result['route'] == 'verify_sarcasm':
                verify_sarcasm_count += 1
                print("✓ 触发 verify_sarcasm")

            self.test_results.append({
                "test_type": "sarcasm",
                "case_id": i,
                "text": case['text'],
                "route": result['route'],
                "rule_id": result['rule_id'],
                "triggered_verify": result['route'] == 'verify_sarcasm'
            })

        print(f"\n反讽验证触发次数: {verify_sarcasm_count}/5")
        return {"verify_sarcasm_triggered": verify_sarcasm_count}

    def test_biz_ambiguity_cases(self) -> Dict[str, int]:
        """
        测试主体验证 (verify_biz)
        设计3个低置信度触发案例

        HIGH_RISK_FUZZY 模式（After Task 2: coarse-grained）：
        - ("neutral", "投诉")
        """
        print("\n" + "="*80)
        print("测试 2: 主体验证 (verify_biz)")
        print("="*80)

        biz_cases = [
            # Case 1: neutral + 投诉 (低置信度)
            {
                "text": "嗯，这个事情吧，好像有点问题需要处理一下",
                "expected_route": "verify_biz",
                "description": "中性情绪 + 投诉意图（低置信度）"
            },
            # Case 2: neutral + 投诉
            {
                "text": "感觉这个设计做得不太对，可能需要改进",
                "expected_route": "verify_biz",
                "description": "中性情绪 + 投诉（模糊态）"
            },
            # Case 3: neutral + 投诉
            {
                "text": "有时候会卡住，不知道怎么回事",
                "expected_route": "verify_biz",
                "description": "中性情绪 + 投诉（模糊态）"
            }
        ]

        verify_biz_count = 0
        for i, case in enumerate(biz_cases, 1):
            print(f"\n案例 {i}: {case['description']}")
            print(f"文本: {case['text']}")

            result = self.router.route(case['text'])

            print(f"路由: {result['route']}")
            print(f"规则ID: {result['rule_id']}")
            print(f"规则描述: {result['rule_desc']}")

            if result['prob_dict']:
                top_emotion = max(result['prob_dict']['emotion'].items(), key=lambda x: x[1])
                top_intent = max(result['prob_dict']['intent'].items(), key=lambda x: x[1])
                print(f"Top Emotion: {top_emotion}")
                print(f"Top Intent: {top_intent}")

            if result['route'] == 'verify_biz':
                verify_biz_count += 1
                print("✓ 触发 verify_biz")

            self.test_results.append({
                "test_type": "biz",
                "case_id": i,
                "text": case['text'],
                "route": result['route'],
                "rule_id": result['rule_id'],
                "triggered_verify": result['route'] == 'verify_biz'
            })

        print(f"\n主体验证触发次数: {verify_biz_count}/3")
        return {"verify_biz_triggered": verify_biz_count}

    def test_fallback_case(self) -> Dict[str, Any]:
        """
        测试 Fallback 机制
        强制超时场景，验证 [Fallback] 标记
        """
        print("\n" + "="*80)
        print("测试 3: Fallback 机制")
        print("="*80)

        # 这个测试需要实际的 LLM 超时，这里模拟测试
        # 在真实场景中，可以手动触发超时或使用 mock
        print("\n注意: Fallback 测试需要实际 LLM 超时场景")
        print("模拟测试: 检查 Router 是否正确处理超时")

        # 创建一个测试用例，期望触发 fallback
        test_text = "这是一个很长的测试文本，用于测试超时机制" * 50

        print(f"\n文本长度: {len(test_text)} 字符")
        print("路由中...")

        try:
            result = self.router.route(test_text)
            print(f"路由: {result['route']}")

            # 检查响应中是否有 [Fallback] 标记
            has_fallback = False
            if 'llm_response' in result:
                print(f"LLM响应长度: {len(result['llm_response'])}")
                if '[Fallback]' in result['llm_response']:
                    has_fallback = True
                    print("✓ 检测到 [Fallback] 标记")

            self.test_results.append({
                "test_type": "fallback",
                "text": test_text[:100] + "...",
                "route": result.get('route', 'unknown'),
                "has_fallback_marker": has_fallback
            })

            return {"fallback_detected": has_fallback}

        except Exception as e:
            print(f"超时测试异常: {e}")
            return {"fallback_detected": False, "error": str(e)}

    def test_silent_route_cases(self) -> Dict[str, int]:
        """
        测试静默路由 (silent)
        3个表达类意图案例

        SELF_DOMAIN 模式（After Task 0: expression types remapped/masked）：
        - 表达-抒发 -> masked as -100 (其它)
        - 表达-吐槽 -> remapped to 投诉(0)
        - 表达-调侃 -> masked as -100 (其它)
        Note: After Task 2, these may route to other_intercept if low confidence
        """
        print("\n" + "="*80)
        print("测试 4: 静默路由 (silent)")
        print("="*80)

        silent_cases = [
            # Case 1: 表达-抒发 -> -100 masked
            {
                "text": "今天天气真好，出去走走心情不错",
                "expected_route": "other_intercept",  # After Task 2: low confidence -> other_intercept
                "description": "表达-抒发（masked as 其它）"
            },
            # Case 2: 表达-吐槽 -> 投诉(0)
            {
                "text": "哎，最近真是倒霉透了，什么都要重新来",
                "expected_route": "direct",  # After Task 2: remapped to 投诉
                "description": "表达-吐槽（remapped to 投诉）"
            },
            # Case 3: 表达-调侃 -> -100 masked
            {
                "text": "哈哈，这事儿真是太搞笑了，我都无语了",
                "expected_route": "other_intercept",  # After Task 2: low confidence -> other_intercept
                "description": "表达-调侃（masked as 其它）"
            }
        ]

        silent_count = 0
        for i, case in enumerate(silent_cases, 1):
            print(f"\n案例 {i}: {case['description']}")
            print(f"文本: {case['text']}")

            result = self.router.route(case['text'])

            print(f"路由: {result['route']}")
            print(f"规则ID: {result['rule_id']}")
            print(f"规则描述: {result['rule_desc']}")

            if result['prob_dict']:
                top_emotion = max(result['prob_dict']['emotion'].items(), key=lambda x: x[1])
                top_intent = max(result['prob_dict']['intent'].items(), key=lambda x: x[1])
                print(f"Top Emotion: {top_emotion}")
                print(f"Top Intent: {top_intent}")

            if result['route'] == 'silent':
                silent_count += 1
                print("✓ 触发 silent 路由")

            self.test_results.append({
                "test_type": "silent",
                "case_id": i,
                "text": case['text'],
                "route": result['route'],
                "rule_id": result['rule_id'],
                "triggered_silent": result['route'] == 'silent'
            })

        print(f"\n静默路由触发次数: {silent_count}/3")
        return {"silent_triggered": silent_count}

    def test_full_pipeline(self) -> Dict[str, bool]:
        """
        测试完整管道：route → rule_id → llm_response
        验证整个流程是否正常工作
        """
        print("\n" + "="*80)
        print("测试 5: 完整管道验证")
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
        print("测试 6: 200样本真实数据分布分析")
        print("="*80)

        test_file = project_root / "predict" / "results" / "router_200_sample_results.jsonl"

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
            "fallback": {"detected": 0, "not_detected": 0}
        }

        for result in self.test_results:
            test_type = result['test_type']

            if test_type == "sarcasm":
                test_summary["sarcasm"]["triggered"] += result.get("triggered_verify", 0)
            elif test_type == "biz":
                test_summary["biz"]["triggered"] += result.get("triggered_verify", 0)
            elif test_type == "silent":
                test_summary["silent"]["triggered"] += result.get("triggered_silent", 0)
            elif test_type == "pipeline":
                if result.get("pipeline_complete", False):
                    test_summary["pipeline"]["complete"] += 1
                else:
                    test_summary["pipeline"]["incomplete"] += 1
            elif test_type == "fallback":
                if result.get("has_fallback_marker", False):
                    test_summary["fallback"]["detected"] += 1
                else:
                    test_summary["fallback"]["not_detected"] += 1

        # 打印总结
        print("\n1. 反讽态验证 (verify_sarcasm)")
        print(f"   触发次数: {test_summary['sarcasm']['triggered']}/{test_summary['sarcasm']['total']}")
        status = "✓ 通过" if test_summary['sarcasm']['triggered'] >= 1 else "⚠ 不足"
        print(f"   状态: {status}")

        print("\n2. 主体验证 (verify_biz)")
        print(f"   触发次数: {test_summary['biz']['triggered']}/{test_summary['biz']['total']}")
        status = "✓ 通过" if test_summary['biz']['triggered'] >= 1 else "⚠ 不足"
        print(f"   状态: {status}")

        print("\n3. 静默路由 (silent)")
        print(f"   触发次数: {test_summary['silent']['triggered']}/{test_summary['silent']['total']}")
        status = "✓ 通过" if test_summary['silent']['triggered'] >= 2 else "⚠ 不足"
        print(f"   状态: {status}")

        print("\n4. 完整管道")
        print(f"   完成: {test_summary['pipeline']['complete']}")
        print(f"   未完成: {test_summary['pipeline']['incomplete']}")
        status = "✓ 通过" if test_summary['pipeline']['complete'] > 0 else "⚠ 异常"
        print(f"   状态: {status}")

        print("\n5. Fallback 机制")
        print(f"   检测到: {test_summary['fallback']['detected']}")
        print(f"   未检测: {test_summary['fallback']['not_detected']}")

        # 保存结果到 JSON
        results_file = project_root / "predict" / "results" / "router_fix_test_results.json"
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
    print("Router 修复验证测试")
    print("="*80)
    print(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    tester = RouterFixTester()

    # 执行所有测试
    results = {}

    # 测试 1: 反讽态验证
    results['sarcasm'] = tester.test_sarcasm_cases()

    # 测试 2: 主体验证
    results['biz'] = tester.test_biz_ambiguity_cases()

    # 测试 3: Fallback 机制
    results['fallback'] = tester.test_fallback_case()

    # 测试 4: 静默路由
    results['silent'] = tester.test_silent_route_cases()

    # 测试 5: 完整管道
    results['pipeline'] = tester.test_full_pipeline()

    # 测试 6: 200样本分布
    results['200_sample'] = tester.test_200_sample_distribution()

    # 生成总结报告
    summary = tester.generate_summary_report()

    print("\n" + "="*80)
    print("所有测试完成")
    print("="*80)

    return results


if __name__ == "__main__":
    main()
