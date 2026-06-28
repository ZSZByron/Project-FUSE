#!/usr/bin/env python3
"""
Gap Analysis Script for FUSE Project
Task 6: 粗类缺口分析

This script analyzes the gap between current training data and target distribution
for all 15 states in the FUSE dataset.

Target Distribution:
- Rare states (0, 6, 8, 11, 13): 400 samples each
- Regular states: 300 samples each

Output:
- FUSE/data/processed/gap_analysis.json
- Gap matrix (coarse intent × emotion)
- Statistics report
"""

import json
import pandas as pd
from collections import defaultdict, Counter
import os
import sys

def load_jsonl(file_path):
    """Load data from JSONL file"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line.strip()))
    return data

def load_csv(file_path):
    """Load data from CSV file"""
    return pd.read_csv(file_path)

def get_state_mappings():
    """Get state to coarse intent/emotion mappings"""
    state_matrix = {
        "投诉,正面": 0,
        "投诉,中性": 1,
        "投诉,负面": 2,
        "咨询,正面": 3,
        "咨询,中性": 4,
        "咨询,负面": 5,
        "建议,正面": 6,
        "建议,中性": 7,
        "建议,负面": 8,
        "表扬,正面": 9,
        "表扬,中性": 10,
        "表扬,负面": 11,
        "其它,正面": 12,
        "其它,中性": 13,
        "其它,负面": 14
    }
    
    # Reverse mapping: state_id -> (coarse_emotion, coarse_intent)
    reverse_mapping = {}
    for intent_emotion, state_id in state_matrix.items():
        coarse_emotion, coarse_intent = intent_emotion.split(',')
        reverse_mapping[state_id] = {
            'coarse_emotion': coarse_emotion,
            'coarse_intent': coarse_intent
        }
    
    return state_matrix, reverse_mapping

def analyze_state_distribution(data, data_name):
    """Analyze state distribution in data"""
    state_counts = Counter()
    
    for item in data:
        state_id = item.get('state_id')
        if state_id is not None and state_id in range(15):
            state_counts[state_id] += 1
    
    print(f"\n=== {data_name} State Distribution ===")
    for state_id in sorted(state_counts.keys()):
        count = state_counts[state_id]
        print(f"State {state_id:2d}: {count:4d} samples")
    
    return state_counts

def calculate_total_distribution(existing_counts, new_labeled_counts):
    """Calculate total distribution by merging existing and new data"""
    total_counts = Counter()
    
    for state_id in range(15):
        existing = existing_counts.get(state_id, 0)
        new_labeled = new_labeled_counts.get(state_id, 0)
        total = existing + new_labeled
        total_counts[state_id] = total
    
    return total_counts

def calculate_gaps(total_counts, new_labeled_counts, reverse_mapping):
    """Calculate gaps for each state"""
    rare_states = {0, 6, 8, 11, 13}
    
    gap_analysis = {}
    total_gap = 0
    
    for state_id in range(15):
        current = total_counts[state_id]
        target = 400 if state_id in rare_states else 300
        gap = max(0, target - current)  # Negative gaps become 0 (surplus)
        
        gap_analysis[f"state_{state_id}"] = {
            "current": current,
            "new_labeled": new_labeled_counts.get(state_id, 0),
            "total": current,
            "target": target,
            "gap": gap,
            "coarse_intent": reverse_mapping[state_id]['coarse_intent'],
            "coarse_emotion": reverse_mapping[state_id]['coarse_emotion']
        }
        
        total_gap += gap
    
    return gap_analysis, total_gap

def generate_gap_matrix(gap_analysis):
    """Generate coarse intent × emotion gap matrix"""
    coarse_intents = ["投诉", "咨询", "建议", "表扬", "其它"]
    coarse_emotions = ["正面", "中性", "负面"]
    
    matrix = {}
    
    for intent in coarse_intents:
        matrix[intent] = {}
        for emotion in coarse_emotions:
            state_key = f"state_{state_matrix[f'{intent},{emotion}']}"
            matrix[intent][emotion] = gap_analysis[state_key]["gap"]
    
    return matrix

def print_statistics_report(gap_analysis, gap_matrix, total_gap):
    """Print comprehensive statistics report"""
    print("\n=== Gap Analysis Statistics Report ===")
    
    print(f"\nTotal Gap: {total_gap} samples needed")
    
    print(f"\n=== Target vs Current Distribution ===")
    print(f"{'State':<8} {'Intent':<8} {'Emotion':<8} {'Current':<8} {'Target':<8} {'Gap':<8}")
    print("-" * 60)
    
    for state_id in range(15):
        state_key = f"state_{state_id}"
        data = gap_analysis[state_key]
        print(f"{state_key:<8} {data['coarse_intent']:<8} {data['coarse_emotion']:<8} "
              f"{data['current']:<8} {data['target']:<8} {data['gap']:<8}")
    
    print(f"\n=== Coarse Intent × Emotion Gap Matrix ===")
    print(f"{'Intent\\Emotion':<12} {'正面':<8} {'中性':<8} {'负面':<8} {'总计':<8}")
    print("-" * 50)
    
    total_by_intent = {}
    for intent in gap_matrix:
        total = sum(gap_matrix[intent].values())
        print(f"{intent:<12} {gap_matrix[intent]['正面']:<8} {gap_matrix[intent]['中性']:<8} "
              f"{gap_matrix[intent]['负面']:<8} {total:<8}")
        total_by_intent[intent] = total
    
    print("-" * 50)
    print(f"{'总计':<12} {sum(gap_matrix['其它'].values()):<8} {sum(gap_matrix['咨询'].values()):<8} "
          f"{sum(gap_matrix['投诉'].values()):<8} {total_gap:<8}")

def main():
    """Main function to execute gap analysis"""
    print("Starting Task 6: Gap Analysis...")
    
    # File paths (absolute paths)
    existing_train_path = "data/processed/train.jsonl"
    augmented_train_path = "data/processed/train_augmented.jsonl"
    new_labeled_path = "data/processed/smp_labeled_raw.csv"
    output_path = "data/processed/gap_analysis.json"
    
    # Check if files exist
    if not os.path.exists(existing_train_path):
        print(f"Error: {existing_train_path} not found")
        return
    
    if not os.path.exists(augmented_train_path):
        print(f"Error: {augmented_train_path} not found")
        return
    
    if not os.path.exists(new_labeled_path):
        print(f"Error: {new_labeled_path} not found")
        return
    
    # Load data
    print("Loading training data...")
    existing_train = load_jsonl(existing_train_path)
    augmented_train = load_jsonl(augmented_train_path)
    new_labeled_data = load_csv(new_labeled_path)
    
    # Merge existing training data
    existing_data = existing_train + augmented_train
    
    # Get state mappings
    global state_matrix
    state_matrix, reverse_mapping = get_state_mappings()
    
    # Analyze distributions
    print("\nAnalyzing state distributions...")
    existing_counts = analyze_state_distribution(existing_data, "Existing Training")
    new_labeled_counts = analyze_state_distribution(
        new_labeled_data.to_dict('records'), "New Labeled Data"
    )
    
    # Calculate total distribution
    total_counts = calculate_total_distribution(existing_counts, new_labeled_counts)
    
    print(f"\n=== Total State Distribution ===")
    for state_id in sorted(total_counts.keys()):
        count = total_counts[state_id]
        print(f"State {state_id:2d}: {count:4d} samples")
    
    # Calculate gaps
    gap_analysis, total_gap = calculate_gaps(total_counts, new_labeled_counts, reverse_mapping)
    
    # Generate gap matrix
    gap_matrix = generate_gap_matrix(gap_analysis)
    
    # Print statistics
    print_statistics_report(gap_analysis, gap_matrix, total_gap)
    
    # Save results
    print(f"\nSaving gap analysis to {output_path}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            "gap_analysis": gap_analysis,
            "gap_matrix": gap_matrix,
            "total_gap": total_gap,
            "rare_states": ["0", "6", "8", "11", "13"],
            "target_distribution": {
                "rare_states": 400,
                "regular_states": 300
            }
        }, f, ensure_ascii=False, indent=2)
    
    print(f"Gap analysis completed successfully!")
    print(f"Total samples needed: {total_gap}")
    print(f"Output saved to: {output_path}")

if __name__ == "__main__":
    main()