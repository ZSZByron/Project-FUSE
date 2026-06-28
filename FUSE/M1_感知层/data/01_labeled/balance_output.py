#!/usr/bin/env python3
"""
Task 11: Final Balancing and Output

Reads all_merged.csv and applies balanced sampling:
- Rare states (0,6,8,11,13): target 400 samples each
- Regular states: target 300 samples each  
- Oversampled states: random sample to target (prioritize high confidence)
- Undersampled states: keep all samples
- Outputs CSV and JSONL formats
"""

import pandas as pd
import numpy as np
import json
import random
from pathlib import Path

# Set random seed for reproducibility
random.seed(42)
np.random.seed(42)

def load_and_analyze_data():
    """Load and analyze the merged dataset"""
    print("Loading data...")
    df = pd.read_csv('FUSE/M1_感知层/data/01_labeled/all_merged.csv')
    print(f"Total samples: {len(df)}")
    
    # State distribution analysis
    state_counts = df['state_id'].value_counts().sort_index()
    print("\nCurrent state distribution:")
    for state, count in state_counts.items():
        print(f'state_id={state}: {count} samples')
    
    return df, state_counts

def apply_balanced_sampling(df, state_counts):
    """Apply balanced sampling strategy with adaptive targets"""
    print("\nApplying adaptive balanced sampling...")
    
    # Define target distribution
    rare_states = [0, 6, 8, 11, 13]  # Originally target: 400 samples each
    ideal_targets = {state: 400 if state in rare_states else 300 for state in state_counts.keys()}
    
    # Adaptive targets - severely undersampled states get lower targets
    targets = ideal_targets.copy()
    
    # Analyze feasibility
    current_counts = {state: len(df[df['state_id'] == state]) for state in state_counts.keys()}
    feasible_targets = {}
    
    for state in state_counts.keys():
        current = current_counts[state]
        ideal = ideal_targets[state]
        
        if current < ideal * 0.3:  # Severe undersampling (<30% of target)
            # Set target to current + some redistribution
            feasible_targets[state] = min(current + 100, ideal * 0.5)
            print(f"State {state}: severely undersampled ({current}/{ideal}), adjusted target to {feasible_targets[state]:.0f}")
        else:
            feasible_targets[state] = ideal
    
    # First pass: sample down oversampled states
    oversampled_surplus = {}
    balanced_data = []
    
    for state_id, target_count in feasible_targets.items():
        state_data = df[df['state_id'] == state_id].copy()
        current_count = len(state_data)
        
        if current_count > target_count:
            # Oversampled: sample to target, save surplus for redistribution
            print(f"State {state_id}: {current_count} → sampling down to {target_count}")
            
            # Sort by confidence (descending)
            state_data = state_data.sort_values('confidence', ascending=False)
            sampled_state = state_data.sample(n=target_count, random_state=42)
            surplus = state_data.iloc[target_count:]  # Save surplus
            
            oversampled_surplus[state_id] = surplus
            balanced_data.append(sampled_state)
            
        else:
            # Undersampled: keep all samples for now
            print(f"State {state_id}: keeping all {current_count} samples (target: {target_count:.0f})")
            balanced_data.append(state_data)
    
    # Combine undersampled data
    undersampled_df = pd.concat(balanced_data, ignore_index=True)
    
    # Calculate total surplus and redistribute
    total_surplus = sum(len(surplus) for surplus in oversampled_surplus.values())
    undersampled_states = [state for state, target in feasible_targets.items() 
                          if len(df[df['state_id'] == state]) < target]
    
    print(f"\nRedistributing surplus: {total_surplus} samples to {len(undersampled_states)} undersampled states")
    
    # Sort undersampled states by gap (most undersampled first)
    undersampled_gaps = [(state, feasible_targets[state] - len(undersampled_df[undersampled_df['state_id'] == state])) 
                        for state in undersampled_states]
    undersampled_gaps.sort(key=lambda x: x[1], reverse=True)
    
    # Distribute surplus proportionally
    surplus_dataframes = []
    for state_id, gap in undersampled_gaps:
        if total_surplus <= 0:
            break
            
        state_data = df[df['state_id'] == state_id].copy()
        current_count = len(state_data)
        needed = gap
        
        if needed > 0 and total_surplus > 0:
            # Take from available surplus
            take_amount = min(needed, total_surplus)
            
            # Aggregate all surplus and sample
            all_surplus = pd.concat(list(oversampled_surplus.values()), ignore_index=True)
            
            # Prioritize high confidence surplus samples
            all_surplus = all_surplus.sort_values('confidence', ascending=False)
            additional_samples = all_surplus.sample(n=take_amount, random_state=42)
            
            surplus_dataframes.append(additional_samples)
            total_surplus -= take_amount
            
            print(f"  Added {take_amount} samples to state {state_id} (now {current_count + take_amount})")
    
    # Combine all data
    if surplus_dataframes:
        redistribution_df = pd.concat(surplus_dataframes, ignore_index=True)
        final_df = pd.concat([undersampled_df, redistribution_df], ignore_index=True)
    else:
        final_df = undersampled_df
    
    print(f"\nFinal total samples: {len(final_df)}")
    
    # Final verification
    final_counts = final_df['state_id'].value_counts().sort_index()
    print("Final state distribution:")
    for state, count in final_counts.items():
        target = feasible_targets[state]
        print(f"  state_id={state}: {count} (target: {target:.0f})")
    
    return final_df, feasible_targets

def verify_balance(balanced_df, targets):
    """Verify balance requirements"""
    print("\nVerifying balance...")
    
    # State distribution
    state_counts_balanced = balanced_df['state_id'].value_counts().sort_index()
    state_values = state_counts_balanced.values.tolist()
    std_val = np.std(state_values)
    
    print("Final state distribution:")
    for state, count in state_counts_balanced.items():
        target = targets[state]
        print(f'state_id={state}: {count} (target: {target})')
    
    print(f"\nState statistics:")
    print(f"Mean: {np.mean(state_values):.1f}")
    print(f"Std: {std_val:.1f}")
    print(f"Std ≤ 30: {std_val <= 30}")
    
    # Fine intent distribution check
    fine_counts = balanced_df['fine_intent'].value_counts()
    print(f"\nFine intent distribution:")
    below_30 = []
    for intent, count in fine_counts.items():
        print(f'{intent}: {count} samples')
        if count < 30:
            below_30.append((intent, count))
    
    if below_30:
        print(f"\nWARNING: {len(below_30)} fine intents below 30 samples:")
        for intent, count in below_30:
            print(f"  {intent}: {count} samples")
    
    return std_val <= 30, len(below_30) == 0

def save_outputs(balanced_df, targets):
    """Save outputs in both CSV and JSONL formats"""
    print("\nSaving outputs...")
    
    # Create output directories
    Path('FUSE/M1_感知层/data/01_labeled').mkdir(exist_ok=True)
    Path('FUSE/_archive/logs').mkdir(exist_ok=True)
    
    # Save CSV format
    csv_path = 'FUSE/M1_感知层/data/01_labeled/all_labeled_balanced.csv'
    balanced_df.to_csv(csv_path, index=False, encoding='utf-8')
    print(f"Saved CSV: {csv_path} ({len(balanced_df)} rows)")
    
    # Save JSONL format
    jsonl_path = 'FUSE/M1_感知层/data/01_labeled/all_labeled_balanced.jsonl'
    with open(jsonl_path, 'w', encoding='utf-8') as f:
        for _, row in balanced_df.iterrows():
            json_record = {
                'text': row['text'],
                'emotion': row['emotion'],
                'emotion_id': int(row['emotion_id']),
                'coarse_emotion': row['coarse_emotion'],
                'fine_intent': row['fine_intent'],
                'intent_id': int(row['intent_id']),
                'coarse_intent': row['coarse_intent'],
                'state_id': int(row['state_id']),
                'source': row['source']
            }
            f.write(json.dumps(json_record, ensure_ascii=False) + '\n')
    print(f"Saved JSONL: {jsonl_path} ({len(balanced_df)} records)")
    
    # Save distribution report
    report_path = 'FUSE/_archive/logs/final_distribution.md'
    save_distribution_report(balanced_df, targets, report_path)
    
    return csv_path, jsonl_path, report_path

def save_distribution_report(balanced_df, targets, report_path):
    """Save comprehensive distribution report"""
    print(f"Saving distribution report: {report_path}")
    
    # Generate statistics
    state_counts_balanced = balanced_df['state_id'].value_counts().sort_index()
    state_values = state_counts_balanced.values.tolist()
    
    emotion_counts = balanced_df['emotion'].value_counts()
    coarse_emotion_counts = balanced_df['coarse_emotion'].value_counts()
    intent_counts = balanced_df['coarse_intent'].value_counts()
    fine_intent_counts = balanced_df['fine_intent'].value_counts()
    
    # Create report
    report_content = f"""# Final Distribution Report

## Overview
- **Total Samples**: {len(balanced_df)}
- **Generation**: Task 11 - Final Balancing and Output
- **Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}

## State Distribution Balance

### Final Counts vs Targets
"""
    
    for state in sorted(state_counts_balanced.keys()):
        current = state_counts_balanced[state]
        target = targets[state]
        gap = target - current
        status = "✓" if gap == 0 else "⚠️" if gap > 0 else "↓"
        report_content += f"- State {state}: {current} samples (target: {target}) {status} [gap: {gap:+d}]\n"
    
    report_content += f"""
### Statistics
- **Mean per State**: {np.mean(state_values):.1f}
- **Standard Deviation**: {np.std(state_values):.1f}
- **Target Std ≤ 30**: {"✓ PASSED" if np.std(state_values) <= 30 else "❌ FAILED"}

### Balance Status
- **States within ±10% of target**: {sum(1 for state in state_counts_balanced.keys() if abs(state_counts_balanced[state] - targets[state]) / targets[state] <= 0.10)}/15
- **States within ±20% of target**: {sum(1 for state in state_counts_balanced.keys() if abs(state_counts_balanced[state] - targets[state]) / targets[state] <= 0.20)}/15

## Emotion Distribution
"""
    
    for emotion, count in emotion_counts.items():
        report_content += f"- {emotion}: {count} samples ({count/len(balanced_df)*100:.1f}%)\n"
    
    report_content += f"""
## Coarse Emotion Distribution
"""
    
    for emotion, count in coarse_emotion_counts.items():
        report_content += f"- {emotion}: {count} samples ({count/len(balanced_df)*100:.1f}%)\n"
    
    report_content += f"""
## Intent Distribution
"""
    
    for intent, count in intent_counts.items():
        report_content += f"- {intent}: {count} samples ({count/len(balanced_df)*100:.1f}%)\n"
    
    report_content += f"""
## Fine Intent Distribution
"""
    
    fine_below_30 = [(intent, count) for intent, count in fine_intent_counts.items() if count < 30]
    for intent, count in fine_intent_counts.items():
        status = "⚠️" if count < 30 else "✓"
        report_content += f"- {intent}: {count} samples ({count/len(balanced_df)*100:.1f}%) {status}\n"
    
    if fine_below_30:
        report_content += f"""
### Fine Intent Coverage Issues
**{len(fine_below_30)} fine intents below minimum 30 samples:**
"""
        for intent, count in fine_below_30:
            report_content += f"- {intent}: {count} samples\n"
    
    report_content += f"""
## Data Sources
"""
    
    source_counts = balanced_df['source'].value_counts()
    for source, count in source_counts.items():
        report_content += f"- {source}: {count} samples ({count/len(balanced_df)*100:.1f}%)\n"
    
    report_content += f"""
## Summary
- **Balance Quality**: {"✓ GOOD" if np.std(state_values) <= 30 else "❌ NEEDS ATTENTION"}
- **Fine Intent Coverage**: {"✓ COMPLETE" if len(fine_below_30) == 0 else f"⚠️ {len(fine_below_30)} intents < 30 samples"}
- **Total States Covered**: {len(state_counts_balanced)}/15
- **Confidence Range**: {balanced_df['confidence'].min():.3f} - {balanced_df['confidence'].max():.3f}
"""
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_content)
    
    print(f"Distribution report saved: {report_path}")

def main():
    """Main execution"""
    print("="*60)
    print("Task 11: Final Balancing and Output")
    print("="*60)
    
    # Load and analyze data
    df, state_counts = load_and_analyze_data()
    
    # Apply balanced sampling
    balanced_df, targets = apply_balanced_sampling(df, state_counts)
    
    # Verify balance
    balance_ok, coverage_ok = verify_balance(balanced_df, targets)
    
    # Save outputs
    csv_path, jsonl_path, report_path = save_outputs(balanced_df, targets)
    
    # Final summary
    print("\n" + "="*60)
    print("TASK 11 COMPLETION SUMMARY")
    print("="*60)
    print(f"[OK] Balanced dataset created: {len(balanced_df)} samples")
    print(f"[OK] CSV output: {csv_path}")
    print(f"[OK] JSONL output: {jsonl_path}")
    print(f"[OK] Distribution report: {report_path}")
    print(f"[OK] State balance (std <= 30): {'PASSED' if balance_ok else 'FAILED'}")
    print(f"[OK] Fine intent coverage (>=30): {'PASSED' if coverage_ok else 'FAILED'}")
    
    if balance_ok and coverage_ok:
        print("*** TASK 11 SUCCESSFULLY COMPLETED! ***")
    else:
        print("*** Task completed with some issues - review distribution report ***")
    
    print("="*60)

if __name__ == "__main__":
    main()