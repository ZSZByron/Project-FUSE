import os
import sys
import json
import asyncio
from typing import Dict, Any

# Add parent directory to path to import from FUSE
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from label_intent import test_api, VALID_LABELS, MODEL, BASE_URL, FEW_SHOT_EXAMPLES

# Mock API key for testing
os.environ['ZHIPU_API_KEY'] = 'test-key'

# Test configuration print
print('=== Configuration Test ===')
print(f'Model: {MODEL}')
print(f'Base URL: {BASE_URL}')
print(f'Valid Labels: {VALID_LABELS}')
print(f'Few Shot Examples length: {len(FEW_SHOT_EXAMPLES)} characters')
print()
print('=== System Prompt Preview ===')
from label_intent import SYSTEM_PROMPT
print(SYSTEM_PROMPT[:500] + '...' if len(SYSTEM_PROMPT) > 500 else SYSTEM_PROMPT)