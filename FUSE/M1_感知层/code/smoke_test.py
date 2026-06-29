#!/usr/bin/env python
"""
FUSE 数据管道全链路验证脚本
运行: python smoke_test.py
成功: 退出码0，输出 "ALL CHECKS PASSED"
"""

import json
import pandas as pd
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent


def test_label_maps():
    """验证 label_maps.json 结构和自洽性"""
    print("Testing label_maps.json...")
    
    # 1. 文件存在且合法JSON
    lm_path = PROJECT_ROOT / "configs" / "label_maps.json"
    assert lm_path.exists(), "label_maps.json not found"
    with open(lm_path, "r", encoding="utf-8") as f:
        lm = json.load(f)
    
    # 2. 包含12个必要字段
    required = [
        "emotion2id", "intent2id", "fine2coarse_emotion", "fine2coarse_intent",
        "coarse_intent_list", "coarse_emotion_list", "state_matrix",
        "matrix_axis_order", "num_emotions", "num_intents", "num_states", "seed"
    ]
    missing = [k for k in required if k not in lm]
    assert not missing, f"Missing keys: {missing}"
    
    # 3. 计数正确
    assert len(lm["emotion2id"]) == 6
    assert len(lm["intent2id"]) == 13
    assert len(lm["state_matrix"]) == 15
    
    # 4. state_id唯一且连续
    sids = list(lm["state_matrix"].values())
    assert len(set(sids)) == 15, "state_ids not unique"
    assert sorted(sids) == list(range(15)), "state_ids not contiguous 0-14"
    
    # 5. state_id公式验证
    ci_list = lm["coarse_intent_list"]
    ce_list = lm["coarse_emotion_list"]
    for key, sid in lm["state_matrix"].items():
        ci, ce = key.split(",")
        expected = ci_list.index(ci) * 3 + ce_list.index(ce)
        assert sid == expected, f"{key}: expected {expected}, got {sid}"
    
    # 6. matrix_axis_order正确
    assert lm["matrix_axis_order"] == "row=intent,col=emotion"
    
    # 7. seed正确
    assert lm["seed"] == 42
    
    print("  PASS: label_maps.json valid")


def test_source_csv():
    """验证源CSV完整性和标签合法性"""
    print("Testing source CSV...")
    
    # 1. 文件可读
    csv_path = PROJECT_ROOT / "data" / "processed" / "smp2020_weibo_emotion_intent_1200.csv"
    assert csv_path.exists(), "CSV not found"
    df = pd.read_csv(csv_path, encoding="utf-8")
    
    # 2. 行数
    assert len(df) >= 1190, f"Too few rows: {len(df)}"
    
    # 3. 列名
    required_cols = ["数据编号", "文本", "情绪标签", "意图标签"]
    assert all(col in df.columns for col in required_cols), f"Missing columns: {required_cols}"
    
    # 4. 加载label_maps验证标签
    lm_path = PROJECT_ROOT / "configs" / "label_maps.json"
    with open(lm_path, "r", encoding="utf-8") as f:
        lm = json.load(f)
    
    # 5. 标签合法性
    valid_emotions = set(lm["emotion2id"].keys())
    valid_intents = set(lm["intent2id"].keys())
    
    emotions = set(df["情绪标签"].unique())
    intents = set(df["意图标签"].unique())
    
    e_missing = emotions - valid_emotions
    i_missing = intents - valid_intents
    
    assert not e_missing, f"Invalid emotions: {e_missing}"
    assert not i_missing, f"Invalid intents: {i_missing}"
    
    # 6. 无空文本
    assert df["文本"].notna().all(), "Empty texts found"
    
    print(f"  PASS: CSV valid ({len(df)} rows)")


def test_jsonl_output():
    """验证JSONL输出文件"""
    print("Testing JSONL output...")
    
    # 1. 三个文件存在
    for split in ["train", "val", "test"]:
        path = PROJECT_ROOT / "data" / "processed" / f"{split}.jsonl"
        assert path.exists(), f"{split}.jsonl not found"
    
    # 2. 行数守恒（按数据编号去重后1192行，不是1200）
    counts = {}
    for split in ["train", "val", "test"]:
        path = PROJECT_ROOT / "data" / "processed" / f"{split}.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            counts[split] = sum(1 for _ in f)
    
    total = counts["train"] + counts["val"] + counts["test"]
    assert total == 1192, f"Row count mismatch: {total} != 1192"
    
    # 3. 字段完整性
    required_fields = ["数据编号", "text", "emotion_id", "intent_id", "state_id", "coarse_emotion", "coarse_intent"]
    for split in ["train", "val", "test"]:
        path = PROJECT_ROOT / "data" / "processed" / f"{split}.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if line_no > 10:  # 只检查前10行
                    break
                record = json.loads(line)
                missing = [f for f in required_fields if f not in record]
                assert not missing, f"{split}.jsonl line {line_no}: missing fields {missing}"
    
    # 4. 值范围
    for split in ["train", "val", "test"]:
        path = PROJECT_ROOT / "data" / "processed" / f"{split}.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                assert 0 <= record["emotion_id"] <= 5
                assert 0 <= record["intent_id"] <= 12
                assert 0 <= record["state_id"] <= 14
    
    # 5. 无重复数据编号（跨文件）
    all_ids = set()
    for split in ["train", "val", "test"]:
        path = PROJECT_ROOT / "data" / "processed" / f"{split}.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                rid = record["数据编号"]
                assert rid not in all_ids, f"Duplicate 数据编号: {rid}"
                all_ids.add(rid)
    
    print(f"  PASS: JSONL output valid (total={total})")


def test_state_coverage():
    """验证分层划分的正确性"""
    print("Testing state coverage...")
    
    # 1. train中15种state_id全部出现
    train_path = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
    train_state_ids = set()
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            train_state_ids.add(record["state_id"])
    
    missing = set(range(15)) - train_state_ids
    assert not missing, f"Missing state_ids in train: {missing}"
    
    # 2. state_id=0在train中存在
    sid0_found = False
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["state_id"] == 0:
                sid0_found = True
                break
    assert sid0_found, "state_id=0 not found in train"
    
    # 3. state_id=0不在val/test中
    for split in ["val", "test"]:
        path = PROJECT_ROOT / "data" / "processed" / f"{split}.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                assert record["state_id"] != 0, f"state_id=0 found in {split}"
    
    print("  PASS: state coverage correct")


def test_mapping_consistency():
    """验证映射一致性（最关键！）"""
    print("Testing mapping consistency...")
    
    # 加载label_maps
    lm_path = PROJECT_ROOT / "configs" / "label_maps.json"
    with open(lm_path, "r", encoding="utf-8") as f:
        lm = json.load(f)
    
    # 加载源CSV获取原始标签
    csv_path = PROJECT_ROOT / "data" / "processed" / "smp2020_weibo_emotion_intent_1200.csv"
    df = pd.read_csv(csv_path, encoding="utf-8")
    
    # 构建映射: 数据编号 -> (原始情绪, 原始意图)
    original_labels = {}
    for _, row in df.iterrows():
        original_labels[row["数据编号"]] = (row["情绪标签"], row["意图标签"])
    
    errors = 0
    # 检查每条JSONL记录
    for split in ["train", "val", "test"]:
        path = PROJECT_ROOT / "data" / "processed" / f"{split}.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                rid = record["数据编号"]
                
                if rid not in original_labels:
                    # 去重后可能有些数据编号不在CSV中
                    continue
                
                orig_emotion, orig_intent = original_labels[rid]
                
                # 检查emotion_id
                expected_emotion_id = lm["emotion2id"][orig_emotion]
                if record["emotion_id"] != expected_emotion_id:
                    errors += 1
                
                # 检查intent_id
                expected_intent_id = lm["intent2id"][orig_intent]
                if record["intent_id"] != expected_intent_id:
                    errors += 1
                
                # 检查coarse_emotion
                expected_ce = lm["fine2coarse_emotion"][orig_emotion]
                if record["coarse_emotion"] != expected_ce:
                    errors += 1
                
                # 检查coarse_intent
                expected_ci = lm["fine2coarse_intent"][orig_intent]
                if record["coarse_intent"] != expected_ci:
                    errors += 1
                
                # 检查state_id公式
                ci_idx = lm["coarse_intent_list"].index(record["coarse_intent"])
                ce_idx = lm["coarse_emotion_list"].index(record["coarse_emotion"])
                expected_sid = ci_idx * 3 + ce_idx
                if record["state_id"] != expected_sid:
                    errors += 1
    
    assert errors == 0, f"{errors} mapping inconsistencies found"
    print("  PASS: all mappings consistent")


def test_dataset_integration():
    """验证MTLDataset能加载JSONL"""
    print("Testing dataset integration...")
    
    # 1. 导入
    try:
        from src.dataset import MTLDataset, collate_fn
    except ImportError as e:
        raise AssertionError(f"Failed to import: {e}")
    
    # 2. 实例化
    train_path = PROJECT_ROOT / "data" / "processed" / "train.jsonl"
    ds = MTLDataset(str(train_path))
    assert len(ds) > 0, "Dataset is empty"
    
    # 3. 单条返回
    sample = ds[0]
    required_keys = ["text", "emotion_label", "intent_label", "state_id", "数据编号"]
    missing = [k for k in required_keys if k not in sample]
    assert not missing, f"Missing keys: {missing}"
    
    # 4. 值范围
    assert isinstance(sample["emotion_label"], int)
    assert isinstance(sample["intent_label"], int)
    assert isinstance(sample["state_id"], int)
    assert sample["emotion_label"] in range(6) or sample["emotion_label"] == -100
    assert sample["intent_label"] in range(13) or sample["intent_label"] == -100
    assert sample["state_id"] in range(15)
    
    # 5. -100掩码
    ds_masked = MTLDataset(str(train_path), rare_state_ids=set([0]))
    masked_found = False
    for i in range(len(ds_masked)):
        if ds_masked[i]["state_id"] == 0:
            assert ds_masked[i]["emotion_label"] == -100
            assert ds_masked[i]["intent_label"] == -100
            masked_found = True
            break
    assert masked_found, "No masked sample found"
    
    print("  PASS: dataset integration OK")


def main():
    """运行所有验证"""
    tests = [
        ("label_maps", test_label_maps),
        ("source_csv", test_source_csv),
        ("jsonl_output", test_jsonl_output),
        ("state_coverage", test_state_coverage),
        ("mapping_consistency", test_mapping_consistency),
        ("dataset_integration", test_dataset_integration),
    ]
    
    print("=" * 60)
    print("FUSE Data Pipeline Smoke Test")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            test_func()
            passed += 1
        except AssertionError as e:
            print(f"  FAIL: {e}")
            failed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            failed += 1
    
    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed == 0:
        print("ALL CHECKS PASSED")
        sys.exit(0)
    else:
        print(f"FAILED: {failed} test(s)")
        sys.exit(1)


if __name__ == "__main__":
    main()
