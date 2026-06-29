#!/usr/bin/env python3
"""
SMP Data Loading and Cleaning Script

Loads and cleans SMP2020 and SMP2017 datasets for FUSE project.

SMP2020: JSON lines format with id/content/label fields
SMP2017: Plain text files with scene-based categorization

Output: FUSE/M1_感知层/data/01_labeled/smp_clean.csv
Columns: smp_id, text, smp_emotion, source

Cleaning Rules:
1. Remove empty text and whitespace-only lines
2. Truncate text longer than 500 characters
3. Remove pure URL/mention-only lines
4. Remove duplicates across all sources (SMP2020 + SMP2017)
5. Remove duplicates against existing train.jsonl/train_augmented.jsonl

Author: FUSE Project
Date: 2026-06-17
"""

import json
import os
import re
import logging
import pandas as pd
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('smp_data_loading.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

# Constants
SMP2020_USUAL_PATH = "H:\\AI chat\\SMP2020-EWECT\\train_data\\usual_train.txt"
SMP2020_VIRUS_PATH = "H:\\AI chat\\SMP2020-EWECT\\train_data\\virus_train.txt"
SMP2017_DIR = "H:\\AI chat\\SMP2017-ECDT\\LREC\\ReleasedData\\Task1data\\train"
OUTPUT_PATH = "FUSE/M1_感知层/data/01_labeled/smp_clean.csv"

# Text cleaning constants
MAX_TEXT_LENGTH = 500
URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
MENTION_PATTERN = re.compile(r'^@\w+$')
URL_OR_MENTION_PATTERN = re.compile(r'^https?://\S+$|^www\.\S+$|^@\w+$')

# Emotion labels mapping (SMP2020)
EMOTION_LABELS = ['angry', 'fear', 'happy', 'neutral', 'sad', 'surprise']

def clean_text(text):
    """Clean text according to specified rules."""
    if not text or not isinstance(text, str):
        return None
    
    # Remove empty lines and whitespace-only lines
    text = text.strip()
    if not text:
        return None
    
    # Truncate if too long
    if len(text) > MAX_TEXT_LENGTH:
        text = text[:MAX_TEXT_LENGTH]
    
    # Remove pure URL or mention lines
    if URL_OR_MENTION_PATTERN.match(text):
        return None
    
    return text

def load_smp2020_data(file_path, source_name):
    """Load SMP2020 data from JSON lines file."""
    logging.info(f"Loading SMP2020 data from: {file_path}")
    
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            # Read entire file content as JSON array
            content = f.read().strip()
            if not content.startswith('[') or not content.endswith(']'):
                logging.error(f"Invalid JSON format in {file_path}")
                return data
            
            # Parse JSON array
            json_data = json.loads(content)
            
            for item in json_data:
                # Validate required fields
                if not all(key in item for key in ['id', 'content', 'label']):
                    logging.warning(f"Missing required fields in item: {item}")
                    continue
                
                # Clean text
                cleaned_text = clean_text(item['content'])
                if cleaned_text is None:
                    continue
                
                # Validate emotion label
                if item['label'] not in EMOTION_LABELS:
                    logging.warning(f"Invalid emotion label: {item['label']}")
                    continue
                
                # Extract smp_id from id field
                smp_id = f"smp2020_{item['id']}"
                
                data.append({
                    'smp_id': smp_id,
                    'text': cleaned_text,
                    'smp_emotion': item['label'],
                    'source': source_name
                })
                
    except Exception as e:
        logging.error(f"Error loading SMP2020 data from {file_path}: {e}")
    
    logging.info(f"Loaded {len(data)} records from {file_path}")
    return data

def load_smp2017_data(directory):
    """Load SMP2017 data from train_*.txt files."""
    logging.info(f"Loading SMP2017 data from: {directory}")
    
    data = []
    scene_files = []
    
    # Find all train_*.txt files
    try:
        for file_name in os.listdir(directory):
            if file_name.startswith('train_') and file_name.endswith('.txt'):
                scene_files.append(file_name)
    except Exception as e:
        logging.error(f"Error reading SMP2017 directory {directory}: {e}")
        return data
    
    # Process each scene file
    for file_name in scene_files:
        file_path = os.path.join(directory, file_name)
        scene_name = file_name[6:-4]  # Remove 'train_' prefix and '.txt' suffix
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    
                    # Skip empty lines
                    if not line:
                        continue
                    
                    # Remove line number prefix (format: "1: text")
                    if ':' in line:
                        parts = line.split(':', 1)
                        if len(parts) == 2 and parts[0].strip().isdigit():
                            text = parts[1].strip()
                        else:
                            text = line
                    else:
                        text = line
                    
                    # Clean text
                    cleaned_text = clean_text(text)
                    if cleaned_text is None:
                        continue
                    
                    # Extract smp_id
                    smp_id = f"smp2017_{scene_name}_{line_num}"
                    
                    data.append({
                        'smp_id': smp_id,
                        'text': cleaned_text,
                        'smp_emotion': None,
                        'source': 'smp2017'
                    })
                    
        except Exception as e:
            logging.error(f"Error processing {file_path}: {e}")
            continue
    
    logging.info(f"Loaded {len(data)} records from {len(scene_files)} SMP2017 files")
    return data

def load_existing_duplicates():
    """Load existing texts from train.jsonl and train_augmented.jsonl for duplicate removal."""
    duplicates = set()
    duplicate_files = [
        "FUSE/M1_感知层/data/01_labeled/train.jsonl",
        "FUSE/M1_感知层/data/01_labeled/train_augmented.jsonl"
    ]
    
    for file_path in duplicate_files:
        if os.path.exists(file_path):
            logging.info(f"Loading duplicate references from: {file_path}")
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            try:
                                data = json.loads(line)
                                if 'text' in data:
                                    duplicates.add(data['text'])
                            except json.JSONDecodeError:
                                continue
                logging.info(f"Loaded {len(duplicates)} existing texts for duplicate checking")
            except Exception as e:
                logging.error(f"Error loading duplicates from {file_path}: {e}")
    
    return duplicates

def load_smp_cleaned_data():
    """Load existing SMP cleaned data for duplicate removal."""
    duplicates = set()
    file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed", "smp_clean.csv")
    
    if os.path.exists(file_path):
        logging.info(f"Loading existing SMP cleaned data for duplicate checking")
        try:
            df = pd.read_csv(file_path, encoding='utf-8')
            if 'text' in df.columns:
                duplicates.update(df['text'].tolist())
                logging.info(f"Loaded {len(duplicates)} existing SMP texts")
        except Exception as e:
            logging.error(f"Error loading existing SMP data: {e}")
    
    return duplicates

def main():
    """Main function to load and clean SMP data."""
    logging.info("Starting SMP data loading and cleaning process")
    
    # Initialize statistics
    stats = {
        'smp2020_usual_original': 0,
        'smp2020_virus_original': 0,
        'smp2017_original': 0,
        'smp2020_usual_cleaned': 0,
        'smp2020_virus_cleaned': 0,
        'smp2017_cleaned': 0,
        'after_text_cleaning': 0,
        'after_duplicate_removal': 0,
        'after_existing_duplicates': 0,
        'final_count': 0
    }
    
    # Step 1: Load SMP2020 data
    logging.info("Step 1: Loading SMP2020 data")
    
    smp2020_usual = load_smp2020_data(SMP2020_USUAL_PATH, 'smp2020')
    stats['smp2020_usual_original'] = len(smp2020_usual)
    stats['smp2020_usual_cleaned'] = len(smp2020_usual)
    
    smp2020_virus = load_smp2020_data(SMP2020_VIRUS_PATH, 'smp2020')
    stats['smp2020_virus_original'] = len(smp2020_virus)
    stats['smp2020_virus_cleaned'] = len(smp2020_virus)
    
    # Step 2: Load SMP2017 data
    logging.info("Step 2: Loading SMP2017 data")
    
    smp2017 = load_smp2017_data(SMP2017_DIR)
    stats['smp2017_original'] = len(smp2017)
    stats['smp2017_cleaned'] = len(smp2017)
    
    # Step 3: Combine all data
    all_data = smp2020_usual + smp2020_virus + smp2017
    stats['after_text_cleaning'] = len(all_data)
    
    # Step 4: Remove duplicates within current batch
    logging.info("Step 3: Removing duplicates within current data")
    
    # Remove text-level duplicates (keep first occurrence)
    seen_texts = set()
    unique_data = []
    
    for item in all_data:
        if item['text'] not in seen_texts:
            seen_texts.add(item['text'])
            unique_data.append(item)
    
    stats['after_duplicate_removal'] = len(unique_data)
    
    # Step 5: Remove duplicates against existing data
    logging.info("Step 4: Removing duplicates against existing data")
    
    existing_duplicates = load_existing_duplicates()
    existing_smp_duplicates = load_smp_cleaned_data()
    all_existing_duplicates = existing_duplicates.union(existing_smp_duplicates)
    
    final_data = []
    duplicates_removed = 0
    for item in unique_data:
        if item['text'] not in all_existing_duplicates:
            final_data.append(item)
        else:
            duplicates_removed += 1
    
    stats['after_existing_duplicates'] = len(final_data)
    stats['final_count'] = len(final_data)
    
    if duplicates_removed > 0:
        logging.info(f"Removed {duplicates_removed} duplicates against existing data")
    else:
        logging.info("No duplicates found against existing data")
    
    # Step 6: Create DataFrame and save
    logging.info("Step 5: Creating output DataFrame")
    
    df = pd.DataFrame(final_data)
    
    # Ensure output directory exists
    output_dir = os.path.dirname(OUTPUT_PATH)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save to CSV
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed", "smp_clean.csv")
    df.to_csv(output_path, index=False, encoding='utf-8')
    logging.info(f"Saved cleaned data to: {output_path}")
    
    # Step 7: Print statistics
    print("\n" + "="*60)
    print("SMP DATA CLEANING STATISTICS")
    print("="*60)
    print(f"SMP2020 usual_train.txt original: {stats['smp2020_usual_original']}")
    print(f"SMP2020 usual_train.txt cleaned: {stats['smp2020_usual_cleaned']}")
    print(f"SMP2020 virus_train.txt original: {stats['smp2020_virus_original']}")
    print(f"SMP2020 virus_train.txt cleaned: {stats['smp2020_virus_cleaned']}")
    print(f"SMP2017 total original: {stats['smp2017_original']}")
    print(f"SMP2017 total cleaned: {stats['smp2017_cleaned']}")
    print(f"After text cleaning: {stats['after_text_cleaning']}")
    print(f"After duplicate removal (internal): {stats['after_duplicate_removal']}")
    print(f"After existing duplicates removal: {stats['after_existing_duplicates']}")
    print(f"FINAL COUNT: {stats['final_count']}")
    print("="*60)
    
    # Print emotion distribution for SMP2020
    smp2020_data = [item for item in final_data if item['source'] == 'smp2020']
    if smp2020_data:
        emotion_counts = {}
        for item in smp2020_data:
            emotion = item['smp_emotion']
            emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
        
        print("\nSMP2020 EMOTION DISTRIBUTION:")
        print("-" * 30)
        for emotion in EMOTION_LABELS:
            count = emotion_counts.get(emotion, 0)
            print(f"{emotion}: {count}")
    
    # Print SMP2017 scene distribution
    smp2017_data = [item for item in final_data if item['source'] == 'smp2017']
    if smp2017_data:
        scene_counts = {}
        for item in smp2017_data:
            smp_id = item['smp_id']
            scene = smp_id.split('_')[1]  # Extract scene from smp_id
            scene_counts[scene] = scene_counts.get(scene, 0) + 1
        
        print(f"\nSMP2017 SCENE DISTRIBUTION (Top 10):")
        print("-" * 30)
        for scene, count in sorted(scene_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"{scene}: {count}")
    
    print("\nProcess completed successfully!")
    return df

if __name__ == "__main__":
    main()