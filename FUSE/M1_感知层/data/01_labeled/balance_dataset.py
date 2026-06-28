"""
balance_dataset.py - Bidirectional Balance Algorithm for Intent and Emotion Dimensions

Implements a 4-phase marginal-independent balancing strategy:
  Phase 1: Augmentation (merge labeled + augmentation pool)
  Phase 2: Intent Dimension Pruning (cap by intent class)
  Phase 3: Emotion Dimension Pruning (cap by emotion class)
  Phase 4: Minimum Class Protection (warn if below threshold)

Deletion strategy: confidence-based sorting (keep highest confidence records).
Augmentation pool may be insufficient - algorithm documents the limitation.

Input:
  - FUSE/M1_感知层/data/01_labeled/deepseek/labeled_with_emotion.jsonl (4582 records)
  - FUSE/M1_感知层/data/01_labeled/deepseek/augmentation_pool.jsonl  (N records)

Output:
  - FUSE/M1_感知层/data/01_labeled/deepseek/balanced_v2.jsonl         (balanced dataset)
  - FUSE/M1_感知层/data/01_labeled/deepseek/deletion_audit_v2.jsonl    (pruned records)
  - FUSE/M1_感知层/data/01_labeled/deepseek/augmentation_audit_v2.jsonl (augmented records)
  - FUSE/M1_感知层/data/01_labeled/deepseek/balance_report_v2.json     (statistics report)
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

# =============================================================================
# Configurable Parameters
# =============================================================================

TARGET_PER_INTENT = 250      # Intent class upper bound (prune above this)
TARGET_PER_EMOTION = 400     # Emotion class upper bound (prune above this)
MIN_INTENT_SIZE = 100        # Intent class lower bound (warn below this)
MIN_EMOTION_SIZE = 200       # Emotion class lower bound (warn below this)

# =============================================================================
# Paths
# =============================================================================

DATA_DIR = Path("FUSE/M1_感知层/data/01_labeled/deepseek")
CONFIG_DIR = Path("FUSE/configs")
OUTPUT_DIR = DATA_DIR  # outputs go alongside input data

INPUT_LABELED = DATA_DIR / "labeled_with_emotion.jsonl"
INPUT_AUG_POOL = DATA_DIR / "augmentation_pool.jsonl"
LABEL_MAPS = CONFIG_DIR / "label_maps.json"

OUTPUT_BALANCED = OUTPUT_DIR / "balanced_v2.jsonl"
OUTPUT_DELETION_AUDIT = OUTPUT_DIR / "deletion_audit_v2.jsonl"
OUTPUT_AUG_AUDIT = OUTPUT_DIR / "augmentation_audit_v2.jsonl"
OUTPUT_REPORT = OUTPUT_DIR / "balance_report_v2.json"


# =============================================================================
# Utility Functions
# =============================================================================

def load_jsonl(filepath: Path) -> list:
    """Load a JSONL file into a list of dicts. Returns empty list if missing."""
    if not filepath.exists():
        print(f"[WARN] File not found: {filepath}")
        return []
    with open(filepath, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_jsonl(records: list, filepath: Path) -> None:
    """Save a list of dicts to JSONL with UTF-8 encoding."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_json(obj, filepath: Path) -> None:
    """Save dict/list to JSON with UTF-8 encoding and indentation."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def print_distribution(name: str, counter: Counter) -> None:
    """Print a sorted distribution with max/min ratio."""
    print(f"\n  {name}:")
    for label, count in sorted(counter.items(), key=lambda x: x[1], reverse=True):
        print(f"    {label}: {count}")
    if counter:
        ratio = max(counter.values()) / min(counter.values())
        print(f"  Max/min ratio: {max(counter.values())}/{min(counter.values())} = {ratio:.2f}")


# =============================================================================
# Phase Functions
# =============================================================================

def phase1_augmentation(
    labeled_data: list,
    aug_pool: list,
) -> tuple[list, list]:
    """
    Phase 1: Merge labeled data with augmentation pool.

    Returns:
        (merged_data, augmentation_audit_records)
    """
    print("\n" + "=" * 60)
    print("Phase 1: AUGMENTATION")
    print("=" * 60)

    # Count per intent before augmentation
    intent_counts_before = Counter(r["fine_intent"] for r in labeled_data)
    print(f"\n  Labeled data: {len(labeled_data)} records")
    print_distribution("Intent distribution (before)", intent_counts_before)

    # Build augmentation audit entries
    aug_audit = []
    for r in aug_pool:
        aug_audit.append({
            "text": r["text"],
            "fine_intent": r["fine_intent"],
            "emotion": r["emotion"],
            "confidence": r.get("confidence", 0.9),
            "emotion_source": r.get("emotion_source", "smp_aug"),
            "intent_source": r.get("intent_source", "deepseek"),
            "reason": "augmentation",
        })

    # Merge
    merged = labeled_data + aug_pool

    # Count after augmentation
    intent_counts_after = Counter(r["fine_intent"] for r in merged)
    print(f"\n  Augmentation pool: {len(aug_pool)} records")
    print(f"  Merged total: {len(merged)} records")
    print_distribution("Intent distribution (after merge)", intent_counts_after)

    # Identify scarcity classes (below target)
    print(f"\n  Scarcity analysis (target={TARGET_PER_INTENT}):")
    scarcity_classes = []
    for intent, count in sorted(intent_counts_after.items(), key=lambda x: x[1]):
        deficit = TARGET_PER_INTENT - count
        status = "SCARCE" if deficit > 0 else "OK"
        if deficit > 0:
            scarcity_classes.append((intent, count, deficit))
        print(f"    {intent}: {count} ({status}, deficit={deficit})")

    if scarcity_classes:
        total_deficit = sum(d for _, _, d in scarcity_classes)
        print(f"\n  [INFO] {len(scarcity_classes)} classes below target, total deficit={total_deficit}")
        if len(aug_pool) < total_deficit:
            print(f"  [WARN] Augmentation pool ({len(aug_pool)}) is insufficient for total deficit ({total_deficit})")
            print(f"  [WARN] Augmentation pool covers {len(aug_pool)/total_deficit*100:.1f}% of deficit")
    else:
        print("\n  [OK] All intent classes at or above target.")

    return merged, aug_audit


def phase2_intent_pruning(
    data: list,
) -> tuple[list, list]:
    """
    Phase 2: Intent Dimension Pruning.

    For each intent class > TARGET_PER_INTENT:
      - Sort by confidence descending
      - Keep top TARGET_PER_INTENT
      - Audit-log the rest for deletion

    Returns:
        (survivors, deletion_audit_records)
    """
    print("\n" + "=" * 60)
    print("Phase 2: INTENT PRUNING")
    print("=" * 60)

    # Group by fine_intent
    by_intent = defaultdict(list)
    for r in data:
        by_intent[r["fine_intent"]].append(r)

    survivors = []
    deletion_audit = []
    total_deleted = 0

    for intent in sorted(by_intent.keys()):
        records = by_intent[intent]
        count = len(records)

        if count > TARGET_PER_INTENT:
            # Sort by confidence descending
            records_sorted = sorted(records, key=lambda r: r.get("confidence", 0.0), reverse=True)
            keep = records_sorted[:TARGET_PER_INTENT]
            drop = records_sorted[TARGET_PER_INTENT:]

            survivors.extend(keep)
            total_deleted += len(drop)

            for r in drop:
                deletion_audit.append({
                    "text": r["text"],
                    "fine_intent": r["fine_intent"],
                    "emotion": r["emotion"],
                    "confidence": r.get("confidence", 0.0),
                    "emotion_source": r.get("emotion_source", "unknown"),
                    "reason": "intent_prune",
                })

            print(f"  {intent}: {count} -> {TARGET_PER_INTENT} (pruned {len(drop)})")
        else:
            survivors.extend(records)
            print(f"  {intent}: {count} -> {count} (keep all)")

    print(f"\n  Total intent-pruned: {total_deleted}")
    print(f"  Survivors after Phase 2: {len(survivors)}")

    return survivors, deletion_audit


def phase3_emotion_pruning(
    data: list,
) -> tuple[list, list]:
    """
    Phase 3: Emotion Dimension Pruning.

    For each emotion class > TARGET_PER_EMOTION:
      - Sort by confidence descending
      - Keep top TARGET_PER_EMOTION
      - Audit-log the rest for deletion

    Returns:
        (survivors, deletion_audit_records)
    """
    print("\n" + "=" * 60)
    print("Phase 3: EMOTION PRUNING")
    print("=" * 60)

    # Group by emotion
    by_emotion = defaultdict(list)
    for r in data:
        by_emotion[r["emotion"]].append(r)

    survivors = []
    deletion_audit = []
    total_deleted = 0

    for emotion in sorted(by_emotion.keys()):
        records = by_emotion[emotion]
        count = len(records)

        if count > TARGET_PER_EMOTION:
            # Sort by confidence descending
            records_sorted = sorted(records, key=lambda r: r.get("confidence", 0.0), reverse=True)
            keep = records_sorted[:TARGET_PER_EMOTION]
            drop = records_sorted[TARGET_PER_EMOTION:]

            survivors.extend(keep)
            total_deleted += len(drop)

            for r in drop:
                deletion_audit.append({
                    "text": r["text"],
                    "fine_intent": r["fine_intent"],
                    "emotion": r["emotion"],
                    "confidence": r.get("confidence", 0.0),
                    "emotion_source": r.get("emotion_source", "unknown"),
                    "reason": "emotion_prune",
                })

            print(f"  {emotion}: {count} -> {TARGET_PER_EMOTION} (pruned {len(drop)})")
        else:
            survivors.extend(records)
            print(f"  {emotion}: {count} -> {count} (keep all)")

    print(f"\n  Total emotion-pruned: {total_deleted}")
    print(f"  Survivors after Phase 3: {len(survivors)}")

    return survivors, deletion_audit


def phase4_min_class_protection(data: list) -> list:
    """
    Phase 4: Minimum Class Protection.

    Check each intent class >= MIN_INTENT_SIZE.
    Check each emotion class >= MIN_EMOTION_SIZE.
    Print WARNING if below minimum (does not force stop or modify data).

    Returns:
        data unchanged (warnings only)
    """
    print("\n" + "=" * 60)
    print("Phase 4: MINIMUM CLASS PROTECTION")
    print("=" * 60)

    intent_counts = Counter(r["fine_intent"] for r in data)
    emotion_counts = Counter(r["emotion"] for r in data)

    warnings = 0

    print(f"\n  Intent minimum check (threshold={MIN_INTENT_SIZE}):")
    for intent, count in sorted(intent_counts.items(), key=lambda x: x[1]):
        status = "OK" if count >= MIN_INTENT_SIZE else "WARNING"
        if count < MIN_INTENT_SIZE:
            warnings += 1
            print(f"    [WARNING] {intent}: {count} < {MIN_INTENT_SIZE}")
        else:
            print(f"    [OK] {intent}: {count}")

    print(f"\n  Emotion minimum check (threshold={MIN_EMOTION_SIZE}):")
    for emotion, count in sorted(emotion_counts.items(), key=lambda x: x[1]):
        status = "OK" if count >= MIN_EMOTION_SIZE else "WARNING"
        if count < MIN_EMOTION_SIZE:
            warnings += 1
            print(f"    [WARNING] {emotion}: {count} < {MIN_EMOTION_SIZE}")
        else:
            print(f"    [OK] {emotion}: {count}")

    if warnings:
        print(f"\n  [SUMMARY] {warnings} class(es) below minimum threshold.")
    else:
        print(f"\n  [OK] All classes meet minimum size requirements.")

    return data


# =============================================================================
# Report Generation
# =============================================================================

def generate_report(
    input_labeled_count: int,
    aug_pool_count: int,
    merged_count: int,
    balanced_data: list,
    deletion_audit: list,
    aug_audit: list,
    intent_prune_count: int,
    emotion_prune_count: int,
) -> dict:
    """Generate balance_report_v2.json with before/after statistics."""
    intent_counts = Counter(r["fine_intent"] for r in balanced_data)
    emotion_counts = Counter(r["emotion"] for r in balanced_data)

    # Input distribution (before balancing)
    # We need to reconstruct "before" distribution from original labeled + aug
    # intent_counts_before is approximated from the plan's known distribution
    # But we can compute it: it's the merged data minus what was pruned

    # Calculate class weights (inverse frequency)
    total_samples = len(balanced_data)
    num_intents = len(intent_counts)
    class_weights = {}
    for intent, count in sorted(intent_counts.items()):
        weight = total_samples / (num_intents * count)
        class_weights[intent] = round(weight, 4)

    # Deletion breakdown
    intent_pruned = [a for a in deletion_audit if a["reason"] == "intent_prune"]
    emotion_pruned = [a for a in deletion_audit if a["reason"] == "emotion_prune"]

    report = {
        "metadata": {
            "total_input": input_labeled_count,
            "augmentation_pool_size": aug_pool_count,
            "merged_total": merged_count,
            "total_balanced": len(balanced_data),
            "total_deleted": len(deletion_audit),
            "total_augmented": len(aug_audit),
            "num_fine_intents": num_intents,
            "num_emotions": len(emotion_counts),
            "balancing_strategy": "4-phase marginal-independent: augment + intent_prune + emotion_prune + min_class_protect",
            "parameters": {
                "target_per_intent": TARGET_PER_INTENT,
                "target_per_emotion": TARGET_PER_EMOTION,
                "min_intent_size": MIN_INTENT_SIZE,
                "min_emotion_size": MIN_EMOTION_SIZE,
            },
        },
        "deletion_breakdown": {
            "intent_prune_count": len(intent_pruned),
            "emotion_prune_count": len(emotion_pruned),
            "total": len(deletion_audit),
        },
        "augmentation_breakdown": {
            "augmented_count": len(aug_audit),
            "sources": dict(Counter(a["intent_source"] for a in aug_audit)),
        },
        "after_balancing": {
            "fine_intent_distribution": dict(sorted(intent_counts.items(), key=lambda x: x[1], reverse=True)),
            "emotion_distribution": dict(sorted(emotion_counts.items(), key=lambda x: x[1], reverse=True)),
            "fine_intent_max_min_ratio": round(max(intent_counts.values()) / min(intent_counts.values()), 2) if intent_counts else 0,
            "emotion_max_min_ratio": round(max(emotion_counts.values()) / min(emotion_counts.values()), 2) if emotion_counts else 0,
        },
        "class_weights": dict(sorted(class_weights.items(), key=lambda x: x[1], reverse=True)),
        "balance_equation": {
            "formula": "balanced = input_labeled + augmented - deleted",
            "calculation": f"{len(balanced_data)} = {input_labeled_count} + {len(aug_audit)} - {len(deletion_audit)}",
            "verified": (input_labeled_count + len(aug_audit) - len(deletion_audit)) == len(balanced_data),
        },
    }

    return report


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    print("=" * 60)
    print("BIDIRECTIONAL BALANCE ALGORITHM")
    print("=" * 60)
    print(f"\nParameters:")
    print(f"  target_per_intent:  {TARGET_PER_INTENT}")
    print(f"  target_per_emotion: {TARGET_PER_EMOTION}")
    print(f"  min_intent_size:    {MIN_INTENT_SIZE}")
    print(f"  min_emotion_size:   {MIN_EMOTION_SIZE}")

    # Load input data
    print(f"\nLoading input data...")
    labeled_data = load_jsonl(INPUT_LABELED)
    aug_pool = load_jsonl(INPUT_AUG_POOL)
    input_count = len(labeled_data)
    aug_count = len(aug_pool)
    print(f"  labeled_with_emotion.jsonl: {input_count} records")
    print(f"  augmentation_pool.jsonl:    {aug_count} records")

    if input_count == 0:
        print("[ERROR] No labeled data found. Aborting.")
        return

    # ---- Phase 1: Augmentation ----
    merged_data, aug_audit = phase1_augmentation(labeled_data, aug_pool)
    merged_count = len(merged_data)

    # ---- Phase 2: Intent Pruning ----
    phase2_survivors, intent_deletions = phase2_intent_pruning(merged_data)

    # ---- Phase 3: Emotion Pruning ----
    phase3_survivors, emotion_deletions = phase3_emotion_pruning(phase2_survivors)

    # ---- Phase 4: Minimum Class Protection ----
    balanced_data = phase4_min_class_protection(phase3_survivors)

    # ---- Combine deletion audits ----
    all_deletions = intent_deletions + emotion_deletions

    # ---- Print final summary ----
    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)
    print(f"  Input labeled:      {input_count}")
    print(f"  Augmentation pool:   {aug_count}")
    print(f"  Merged total:        {merged_count}")
    print(f"  Intent pruned:       {len(intent_deletions)}")
    print(f"  Emotion pruned:      {len(emotion_deletions)}")
    print(f"  Total deleted:       {len(all_deletions)}")
    print(f"  Final balanced:      {len(balanced_data)}")
    print(f"  Balance equation:    {input_count} + {len(aug_audit)} - {len(all_deletions)} = {input_count + len(aug_audit) - len(all_deletions)}")

    intent_counter = Counter(r["fine_intent"] for r in balanced_data)
    emotion_counter = Counter(r["emotion"] for r in balanced_data)
    print_distribution("Final intent distribution", intent_counter)
    print_distribution("Final emotion distribution", emotion_counter)

    # ---- Save outputs ----
    print("\n" + "=" * 60)
    print("SAVING OUTPUTS")
    print("=" * 60)

    save_jsonl(balanced_data, OUTPUT_BALANCED)
    print(f"  balanced_v2.jsonl:         {len(balanced_data)} records")

    save_jsonl(all_deletions, OUTPUT_DELETION_AUDIT)
    print(f"  deletion_audit_v2.jsonl:   {len(all_deletions)} records")

    save_jsonl(aug_audit, OUTPUT_AUG_AUDIT)
    print(f"  augmentation_audit_v2.jsonl: {len(aug_audit)} records")

    report = generate_report(
        input_labeled_count=input_count,
        aug_pool_count=aug_count,
        merged_count=merged_count,
        balanced_data=balanced_data,
        deletion_audit=all_deletions,
        aug_audit=aug_audit,
        intent_prune_count=len(intent_deletions),
        emotion_prune_count=len(emotion_deletions),
    )
    save_json(report, OUTPUT_REPORT)
    print(f"  balance_report_v2.json:     saved")

    # ---- Verification ----
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)

    expected = input_count + len(aug_audit) - len(all_deletions)
    if len(balanced_data) == expected:
        print(f"  [OK] Balance equation verified: {len(balanced_data)} == {expected}")
    else:
        print(f"  [ERROR] Balance equation mismatch: {len(balanced_data)} != {expected}")

    intent_ratio = max(intent_counter.values()) / min(intent_counter.values()) if intent_counter else 0
    emotion_ratio = max(emotion_counter.values()) / min(emotion_counter.values()) if emotion_counter else 0
    print(f"  Intent max/min ratio:  {intent_ratio:.2f}")
    print(f"  Emotion max/min ratio: {emotion_ratio:.2f}")

    print("\n[DONE] Balance complete.")


if __name__ == "__main__":
    main()
