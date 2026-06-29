"""
端到端集成测试：用 200 条测试数据跑全链路

After Tasks 0-4: Router uses 4 coarse-grained intents (投诉, 咨询, 建议, 表扬)
"""
import json
import sys
from pathlib import Path
from tqdm import tqdm
from collections import Counter

# Add project root to path
project_root = Path(__file__).resolve().parents[2]  # Go up to FUSE root
sys.path.insert(0, str(project_root))

from src.m2.code.router import Router


def test_end_to_end(
    test_data_path: str = None,
    output_path: str = None
):
    """
    端到端集成测试

    流程：
        1. 加载测试数据
        2. 对每条数据跑完整 Router 流程
        3. 统计路由分布、法则分布
        4. 保存结果
    """
    # Set default paths if not provided
    if test_data_path is None:
        test_data_path = str(project_root / "predict" / "data" / "test_new_200.jsonl")
    if output_path is None:
        output_path = str(project_root / "predict" / "results" / "router_test_results.jsonl")

    print("="*60)
    print("End-to-End Integration Test")
    print("="*60)

    # 初始化 Router
    print("\n[+] Initializing Router...")
    router = Router()
    print("[+] Router ready")

    # 加载测试数据
    print(f"\n[+] Loading test data from: {test_data_path}")
    test_data = []
    with open(test_data_path, 'r', encoding='utf-8') as f:
        for line in f:
            test_data.append(json.loads(line.strip()))

    print(f"[+] Total samples: {len(test_data)}")

    # 跑全链路
    print("\n[+] Running Router on all samples...")
    results = []
    route_stats = Counter()
    rule_stats = Counter()

    for item in tqdm(test_data, desc="Processing"):
        text = item['text']
        true_emotion = item['emotion_label']

        # Router 流程
        try:
            router_result = router.route(text)

            # 统计
            route_stats[router_result['route']] += 1
            rule_stats[router_result['rule_id']] += 1

            # 合并结果
            result = {
                'text': text,
                'true_emotion': true_emotion,
                'route': router_result['route'],
                'rule_id': router_result['rule_id'],
                'rule_desc': router_result['rule_desc'],
                'prob_dict': router_result['prob_dict'],
                'llm_response': router_result['llm_response'][:200],  # 截断
            }
            results.append(result)

        except Exception as e:
            print(f"\n❌ Error processing: {text[:50]}...")
            print(f"   Error: {e}")
            continue

    # 保存结果
    print(f"\n[+] Saving results to: {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    # 统计报告
    print("\n" + "="*60)
    print("[+] Statistics")
    print("="*60)

    print(f"\n[+] Processed: {len(results)}/{len(test_data)}")

    print(f"\n[+] Route Distribution:")
    for route, count in route_stats.most_common():
        pct = count / len(results) * 100
        print(f"  {route:20s}: {count:3d} ({pct:.1f}%)")

    print(f"\n[+] Rule ID Distribution (Top 10):")
    for rule_id, count in rule_stats.most_common(10):
        pct = count / len(results) * 100
        print(f"  Rule {rule_id:2d}: {count:3d} ({pct:.1f}%)")

    print("\n[+] End-to-End Test Complete!")
    print(f"[+] Results saved to: {output_path}")

    return results, route_stats, rule_stats


if __name__ == "__main__":
    test_end_to_end()
