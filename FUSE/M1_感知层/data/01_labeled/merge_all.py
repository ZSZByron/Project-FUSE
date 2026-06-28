"""
Data Merging and Deduplication Script

Merges multiple data sources:
1. train_augmented.jsonl (2479 samples) - highest priority
2. smp_labeled_with_fine.csv (37,034 samples) - model predictions
3. llm_supplements.csv (optional) - LLM generated

Rules:
- Filter SMP2017 low-quality data (emo_quality="low")
- Text deduplication with priority: existing training > LLM > model predictions
- Unified emotion_id mapping: angry=0, fear=1, happy=2, neutral=3, sad=4, surprise=5
- Unified intent_id mapping using fine2coarse_intent_id
- Calculate state_id for all rows
- Standardize column names: text, emotion, emotion_id, coarse_emotion, fine_intent, intent_id, coarse_intent, state_id, source, confidence

Output: FUSE/M1_感知层/data/01_labeled/all_merged.csv
"""

import json
import pandas as pd
from pathlib import Path
from collections import Counter

# Paths
SCRIPT_DIR = Path(__file__).parent
PROCESSED_DIR = SCRIPT_DIR.parent / "data" / "processed"
CONFIG_DIR = SCRIPT_DIR.parent / "configs"

# Input files
TRAIN_AUG_PATH = PROCESSED_DIR / "train_augmented.jsonl"
SMP_LABELED_PATH = PROCESSED_DIR / "smp_labeled_with_fine.csv"
LLM_SUPPLEMENTS_PATH = PROCESSED_DIR / "llm_supplements.csv"
LABEL_MAPS_PATH = CONFIG_DIR / "label_maps.json"

# Output file
OUTPUT_PATH = PROCESSED_DIR / "all_merged.csv"

def load_label_maps():
    """Load label mappings from config"""
    with open(LABEL_MAPS_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_train_augmented():
    """Load existing training data from JSONL"""
    data = []
    with open(TRAIN_AUG_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    df = pd.DataFrame(data)

    # Map Chinese column names to standard names
    df = df.rename(columns={
        '数据编号': 'data_id',
        'coarse_emotion': 'coarse_emotion',
        'coarse_intent': 'original_coarse_intent'  # Preserve original
    })

    # Add required columns
    df['source'] = 'train_augmented'
    df['confidence'] = 1.0  # Manual labels have high confidence

    # Map emotion_id to fine_grained emotion name
    emotion_id2name = {0: 'angry', 1: 'fear', 2: 'happy', 3: 'neutral', 4: 'sad', 5: 'surprise'}
    df['emotion'] = df['emotion_id'].map(emotion_id2name)

    # Map intent_id to coarse intent name
    intent_id2name = {0: '投诉', 1: '咨询', 2: '建议', 3: '表扬', -100: '其它'}
    df['coarse_intent'] = df['intent_id'].map(intent_id2name)

    # Add fine_intent placeholder (not available in original data)
    # Create fine_intent from coarse_intent for consistency
    df['fine_intent'] = df['coarse_intent']

    # Ensure state_id is calculated (should already exist)
    if 'state_id' not in df.columns:
        df['state_id'] = df.apply(
            lambda row: calculate_state_id(row['coarse_intent'], row['coarse_emotion']),
            axis=1
        )

    return df

def load_smp_labeled(label_maps):
    """Load SMP labeled data with quality filter"""
    df = pd.read_csv(SMP_LABELED_PATH)
    
    # Filter out low-quality data
    before_count = len(df)
    df = df[df['emo_quality'] != 'low'].copy()
    filtered_count = before_count - len(df)
    
    print(f"SMP data: {before_count} samples, filtered {filtered_count} low-quality samples")
    
    # Select and rename columns - handle potential duplicates
    # First, let's check what columns we have
    print(f"Original SMP columns: {list(df.columns)}")
    
    # Remove duplicate columns if any
    df = df.loc[:, ~df.columns.duplicated()]
    
    # Rename columns
    rename_map = {
        'pred_emotion': 'emotion',
        'pred_emotion_id': 'emotion_id',
        'pred_intent': 'temp_coarse_intent',  # Temporary name to avoid collision
        'pred_intent_id': 'intent_id',
        'fine_intent': 'fine_intent',
        'emo_confidence': 'confidence'
    }
    
    # Only rename columns that exist
    for old_col, new_col in rename_map.items():
        if old_col in df.columns:
            df = df.rename(columns={old_col: new_col})
    
    # Handle coarse_intent properly
    if 'temp_coarse_intent' in df.columns:
        if 'coarse_intent' in df.columns:
            # Drop the existing coarse_intent and use the predicted one
            df = df.drop(columns=['coarse_intent'])
        df = df.rename(columns={'temp_coarse_intent': 'coarse_intent'})
    
    # Map intent_id using fine2coarse_intent_id if fine_intent is available
    df['intent_id'] = df['fine_intent'].map(
        label_maps['fine2coarse_intent_id']
    ).fillna(df['intent_id']).astype(int)
    
    # Recalculate state_id to ensure consistency
    df['state_id'] = df.apply(
        lambda row: calculate_state_id(row['coarse_intent'], row['coarse_emotion']),
        axis=1
    )
    
    return df

def load_llm_supplements():
    """Load LLM supplements (optional)"""
    if not LLM_SUPPLEMENTS_PATH.exists():
        print(f"LLM supplements file not found, skipping...")
        return None
    
    # Check if file is empty
    if LLM_SUPPLEMENTS_PATH.stat().st_size == 0:
        print(f"LLM supplements file is empty, skipping...")
        return None
    
    try:
        df = pd.read_csv(LLM_SUPPLEMENTS_PATH)
        if len(df) == 0 or df.empty:
            print(f"LLM supplements has 0 samples, skipping...")
            return None
        return df
    except (pd.errors.EmptyDataError, Exception) as e:
        print(f"LLM supplements file is empty or invalid: {e}, skipping...")
        return None

def calculate_state_id(coarse_intent, coarse_emotion, label_maps=None):
    """Calculate state_id from coarse_intent and coarse_emotion"""
    if label_maps is None:
        label_maps = load_label_maps()
    
    key = f"{coarse_intent},{coarse_emotion}"
    return label_maps['state_matrix'].get(key, -1)

def standardize_columns(df, source_name, label_maps):
    """Standardize column names across all data sources"""
    
    # Ensure all required columns exist
    required_cols = ['text', 'emotion', 'emotion_id', 'coarse_emotion', 
                    'fine_intent', 'intent_id', 'coarse_intent', 'state_id', 
                    'source', 'confidence']
    
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # Add source if not present
    if 'source' not in df.columns:
        df['source'] = source_name
    else:
        # Ensure source value is correct
        df['source'] = source_name
    
    # Add confidence if not present
    if 'confidence' not in df.columns:
        df['confidence'] = 1.0
    
    # Ensure emotion_id is mapped correctly
    emotion2id = label_maps['emotion2id']
    if 'emotion' in df.columns and 'emotion_id' in df.columns:
        # Verify emotion_id matches emotion name
        df['emotion_id'] = df['emotion'].map(emotion2id).fillna(df['emotion_id']).astype(int)
    
    # Select only required columns that exist
    available_cols = [col for col in required_cols if col in df.columns]
    
    # Add missing columns with default values
    for col in required_cols:
        if col not in df.columns:
            if col == 'text':
                df[col] = ''
            elif col in ['emotion', 'coarse_emotion', 'fine_intent', 'coarse_intent']:
                df[col] = 'unknown'
            elif col in ['emotion_id', 'intent_id', 'state_id']:
                df[col] = -1
            elif col == 'confidence':
                df[col] = 0.0
            elif col == 'source':
                df[col] = source_name
    
    return df[required_cols]

def merge_and_deduplicate(train_df, smp_df, llm_df):
    """Merge data sources with deduplication"""
    
    print("\n=== MERGE STATISTICS ===")
    print(f"Train augmented: {len(train_df)} samples")
    print(f"Train columns: {list(train_df.columns)}")
    print(f"SMP labeled: {len(smp_df)} samples")
    print(f"SMP columns: {list(smp_df.columns)}")
    if llm_df is not None:
        print(f"LLM supplements: {len(llm_df)} samples")
        print(f"LLM columns: {list(llm_df.columns)}")
    else:
        print("LLM supplements: Not available")
    
    # Combine all data with priority order
    # Priority: train_augmented > LLM supplements > SMP labeled
    all_dfs = []
    
    # Add train data (highest priority)
    train_df['priority'] = 1
    all_dfs.append(train_df)
    
    # Add LLM data (medium priority)
    if llm_df is not None and len(llm_df) > 0:
        llm_df['priority'] = 2
        all_dfs.append(llm_df)
    
    # Add SMP data (lowest priority)
    smp_df['priority'] = 3
    all_dfs.append(smp_df)
    
    # Reset index for all dataframes to avoid index conflicts
    for i, df in enumerate(all_dfs):
        all_dfs[i] = df.reset_index(drop=True)
    
    # Concatenate all
    combined = pd.concat(all_dfs, ignore_index=True)
    print(f"\nCombined before deduplication: {len(combined)} samples")
    
    # Deduplicate by text, keeping highest priority
    # Sort by priority (ascending) so highest priority comes first
    combined = combined.sort_values('priority', ascending=True)
    
    # Drop duplicates, keeping first occurrence (highest priority)
    before_dedup = len(combined)
    combined = combined.drop_duplicates(subset=['text'], keep='first')
    dedup_count = before_dedup - len(combined)
    
    print(f"Removed {dedup_count} duplicate texts")
    print(f"Final after deduplication: {len(combined)} samples")
    
    # Remove priority column
    combined = combined.drop(columns=['priority'])
    
    return combined

def print_statistics(df):
    """Print comprehensive statistics about merged data"""
    print("\n=== FINAL STATISTICS ===")
    print(f"Total samples: {len(df)}")
    print(f"\nSource distribution:")
    print(df['source'].value_counts().to_string())
    
    print(f"\nEmotion distribution:")
    emotion_counts = df['emotion'].value_counts()
    print(emotion_counts.to_string())
    
    print(f"\nCoarse emotion distribution:")
    coarse_emotion_counts = df['coarse_emotion'].value_counts()
    print(coarse_emotion_counts.to_string())
    
    print(f"\nIntent distribution:")
    intent_counts = df['coarse_intent'].value_counts()
    print(intent_counts.to_string())
    
    print(f"\nState distribution:")
    state_counts = df['state_id'].value_counts().sort_index()
    print(state_counts.to_string())
    
    print(f"\nConfidence statistics:")
    print(df['confidence'].describe().to_string())

def main():
    print("=== DATA MERGING AND DEDUPLICATION ===")
    
    # Load label maps
    print("\nLoading label maps...")
    label_maps = load_label_maps()
    
    # Load data sources
    print("\nLoading data sources...")
    train_df = load_train_augmented()
    smp_df = load_smp_labeled(label_maps)
    llm_df = load_llm_supplements()
    
    # Standardize columns
    print("\nStandardizing columns...")
    train_df = standardize_columns(train_df, 'train_augmented', label_maps)
    smp_df = standardize_columns(smp_df, 'smp_labeled', label_maps)
    
    if llm_df is not None:
        llm_df = standardize_columns(llm_df, 'llm_supplements', label_maps)
    
    # Merge and deduplicate
    merged_df = merge_and_deduplicate(train_df, smp_df, llm_df)
    
    # Sort by source for better readability
    merged_df = merged_df.sort_values(['source', 'state_id']).reset_index(drop=True)
    
    # Print statistics
    print_statistics(merged_df)
    
    # Save to CSV
    print(f"\nSaving merged data to {OUTPUT_PATH}...")
    merged_df.to_csv(OUTPUT_PATH, index=False, encoding='utf-8')
    print("Done!")
    
    # Verify output
    print("\n=== OUTPUT VERIFICATION ===")
    verify_output(merged_df)

def verify_output(df):
    """Verify output meets requirements"""
    required_cols = ['text', 'emotion', 'emotion_id', 'coarse_emotion',
                    'fine_intent', 'intent_id', 'coarse_intent', 'state_id',
                    'source', 'confidence']

    print("Checking required columns...")
    for col in required_cols:
        if col in df.columns:
            print(f"  [OK] {col}")
        else:
            print(f"  [MISSING] {col}")

    print("\nChecking for missing values...")
    for col in required_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            print(f"  [WARNING] {col}: {null_count} missing values")
        else:
            print(f"  [OK] {col}: no missing values")

    print("\nChecking data types...")
    print(f"  emotion_id type: {df['emotion_id'].dtype}")
    print(f"  intent_id type: {df['intent_id'].dtype}")
    print(f"  state_id type: {df['state_id'].dtype}")

    print("\nChecking value ranges...")
    print(f"  emotion_id range: [{df['emotion_id'].min()}, {df['emotion_id'].max()}]")
    print(f"  intent_id range: [{df['intent_id'].min()}, {df['intent_id'].max()}]")
    print(f"  state_id range: [{df['state_id'].min()}, {df['state_id'].max()}]")

if __name__ == "__main__":
    main()
