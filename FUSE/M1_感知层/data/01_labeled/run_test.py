#!/usr/bin/env python3
"""
Test script for label_intent.py
"""

import os
import sys
import asyncio
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from label_intent import test_api, VALID_LABELS, SAMPLE_EXAMPLES

def test_validation():
    """Test the validation without API key"""
    print("=== Testing label_intent.py ===")
    
    # Test sample examples
    print(f"\n1. Testing {len(SAMPLE_EXAMPLES)} sample examples:")
    for example in SAMPLE_EXAMPLES:
        label = example["label"]
        valid = label in VALID_LABELS
        print(f"   '{example['text']}' -> {label} {'OK' if valid else 'FAIL'}")
    
    # Test API function
    print(f"\n2. Testing API function:")
    result = asyncio.run(test_api())
    print(f"   Result: {result}")
    print(f"   Major: {result['major']}")
    print(f"   Minor: {result['minor']}")
    print(f"   Label: {result['label']}")
    print(f"   In valid labels: {'OK' if result['label'] in VALID_LABELS else 'FAIL'}")
    
    # Test configuration
    print(f"\n3. Configuration test:")
    print(f"   Valid labels count: {len(VALID_LABELS)}")
    print(f"   API base URL: https://open.bigmodel.cn/api/paas/v4")
    print(f"   Model: glm-4-flash")
    
    return True

if __name__ == "__main__":
    test_validation()