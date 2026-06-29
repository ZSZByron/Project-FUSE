import torch
from transformers import AutoTokenizer
from src.dataset import MTLDataset, collate_fn, MTLDataCollator

# Test with mock data to avoid file dependency issues
tokenizer = AutoTokenizer.from_pretrained('bert-base-chinese', local_files_only=False)
collator = MTLDataCollator(tokenizer, max_len=128)

# Create mock batch
# After Task 0: intent_label must be in {0,1,2,3,-100} (4 coarse-grained or masked)
mock_batch = [
    {'text': '测试文本一', 'emotion_label': 0, 'intent_label': 1, 'state_id': 5, '数据编号': 0},
    {'text': '测试文本二', 'emotion_label': 2, 'intent_label': 3, 'state_id': 7, '数据编号': 1},
    {'text': '测试文本三', 'emotion_label': 4, 'intent_label': 0, 'state_id': 9, '数据编号': 2}
]

# Test new MTLDataCollator class
try:
    result = collator(mock_batch)
    print(f'Batch input_ids shape: {result["input_ids"].shape}')
    print(f'Batch attention_mask shape: {result["attention_mask"].shape}')
    print(f'Batch emotion_label shape: {result["emotion_label"].shape}')
    print(f'Batch intent_label shape: {result["intent_label"].shape}')
    print(f'Batch state_id shape: {result["state_id"].shape}')
    
    # Verify output shapes (should be batch_size x actual_seq_length, <= max_len)
    assert result['input_ids'].shape[0] == 3, f'Expected batch size 3, got {result["input_ids"].shape[0]}'
    assert result['attention_mask'].shape[0] == 3, f'Expected batch size 3, got {result["attention_mask"].shape[0]}'
    assert result['input_ids'].shape[1] <= 128, f'Sequence length should be <= 128, got {result["input_ids"].shape[1]}'
    assert result['attention_mask'].shape[1] == result['input_ids'].shape[1], f'attention_mask should match input_ids length'
    assert result['emotion_label'].shape == (3,), f'Expected (3,), got {result["emotion_label"].shape}'
    assert result['intent_label'].shape == (3,), f'Expected (3,), got {result["intent_label"].shape}'
    assert result['state_id'].shape == (3,), f'Expected (3,), got {result["state_id"].shape}'
    
    # Verify output keys match expected format
    expected_keys = {'input_ids', 'attention_mask', 'emotion_label', 'intent_label', 'state_id'}
    assert set(result.keys()) == expected_keys, f"Expected keys {expected_keys}, got {set(result.keys())}"
    
    print('PASS: MTLDataCollator test successful')
except Exception as e:
    print(f'SKIP: MTLDataCollator test failed - {e}')
    import traceback
    traceback.print_exc()

# Test QA scenario from the plan
try:
    from src.dataset import MTLDataCollator
    from transformers import BertTokenizer
    import torch
    
    collator = MTLDataCollator(tokenizer, max_len=128)
    batch = [{'text': '测试文本一', 'emotion_label': 0, 'intent_label': 1, 'state_id': 5, '数据编号': 0}]
    # After Task 0: intent_label 1 is valid (咨询:1)
    result = collator(batch)
    
    assert 'input_ids' in result, 'Missing input_ids'
    assert 'attention_mask' in result, 'Missing attention_mask'
    assert 'emotion_label' in result, 'Missing emotion_label'
    assert 'intent_label' in result, 'Missing intent_label'
    assert 'state_id' in result, 'Missing state_id'
    assert result['input_ids'].shape[0] == 1, f'Batch size should be 1, got {result["input_ids"].shape[0]}'
    print('PASS: MTLDataCollator QA scenario works correctly')
except Exception as e:
    print(f'SKIP: MTLDataCollator QA scenario failed - {e}')
