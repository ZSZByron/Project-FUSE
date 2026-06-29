"""
FUSE 多任务学习数据集 — 加载JSONL，支持-100掩码
"""

import json
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, List, Optional, Callable
from warnings import warn


def deprecated(message: str):
    """装饰器：标记函数为已废弃，并显示警告信息"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            warn(f"Function '{func.__name__}' is deprecated. {message}", 
                 DeprecationWarning, stacklevel=2)
            return func(*args, **kwargs)
        return wrapper
    return decorator


class MTLDataCollator:
    """
    Multi-Task Learning Data Collator.
    
    Encapsulates the collate_fn functionality as a class-based collator.
    Handles tokenization and tensor assembly for MTL training.
    """
    
    def __init__(self, tokenizer, max_len: int = 128):
        """
        Initialize the collator.
        
        Args:
            tokenizer: Transformers tokenizer (e.g., BERT-base-chinese)
            max_len: Maximum sequence length for truncation/padding
        """
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        """
        Process a batch of data.
        
        Args:
            batch: List of dicts from MTLDataset.__getitem__
        
        Returns:
            Dictionary of tensors with keys:
            - input_ids: (B, max_len)
            - attention_mask: (B, max_len) 
            - emotion_label: (B,) — int tensor, may contain -100
            - intent_label: (B,) — int tensor, may contain -100
            - state_id: (B,) — int tensor
        """
        # Collect texts
        texts = [item["text"] for item in batch]
        
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        
        # Assemble labels
        emotion_labels = torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long)
        intent_labels = torch.tensor([item["intent_label"] for item in batch], dtype=torch.long)
        state_ids = torch.tensor([item["state_id"] for item in batch], dtype=torch.long)
        
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "emotion_label": emotion_labels,
            "intent_label": intent_labels,
            "state_id": state_ids,
        }


class MTLDataset(Dataset):  # 多任务学习数据集类，继承PyTorch Dataset
    """
    多任务学习数据集。  # 类说明
    
    字段说明：
    - text: 原始文本（由collate_fn中的tokenizer处理）  # 原始中文文本字符串
    - emotion_label: 0-2 (粗粒度: 正面=0/中性=1/负面=2)，可能=-100  # 情感标签ID，-100表示被掩码（不参与损失计算）
    - intent_label: 0-3 (粗粒度: 投诉=0/咨询=1/建议=2/表扬=3) 或 -100  # 意图标签ID，-100表示被掩码
    - state_id: 0-14 (粗粒度，路由用，永远有效)  # 状态ID，由粗粒度意图×情感计算得出
    - 数据编号: 源CSV行号（血缘追踪）  # 原始数据的行号，用于追溯数据来源
    """
    
    def __init__(  # 构造函数
        self,  # 实例自身
        jsonl_path: str,  # JSONL数据文件路径
        rare_state_ids: Optional[set] = None,  # 稀有状态ID集合，这些状态的样本将被掩码
    ):
        """
        Args:
            jsonl_path: JSONL文件路径
            rare_state_ids: set of int — 这些state_id的样本标签置为-100
                            (从val/test的角度：模型不应在这些状态上被评估)
                            当前稀有状态: {0} (投诉+正面，仅1条)
        """
        self.jsonl_path = Path(jsonl_path)  # 转换为Path对象
        self.rare_state_ids = rare_state_ids or set()  # 初始化稀有状态集合，默认为空
        self.data = self._load_data()  # 加载数据
    
    def _load_data(self) -> List[Dict]:
        """加载JSONL数据，应用-100掩码"""
        data = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                record = json.loads(line.strip())
                
                state_id = record["state_id"]
                emotion_label = record["emotion_id"]
                intent_label = record["intent_id"]
                
                if state_id in self.rare_state_ids:
                    emotion_label = -100
                    intent_label = -100
                
                data.append({
                    "text": record["text"],
                    "emotion_label": emotion_label,
                    "intent_label": intent_label,
                    "state_id": state_id,
                    "数据编号": record["数据编号"],
                })
        return data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        return self.data[idx]


@deprecated("使用 MTLDataCollator 类替代此函数，即将在 Task 7 中替换")
def collate_fn(batch: List[Dict], tokenizer: Callable, max_len: int = 128) -> Dict[str, torch.Tensor]:  # DataLoader的批处理函数
    """
    DataLoader的collate函数 — tokenize + 组装tensor。  # 函数说明
    
    Args:
        batch: list of dict from MTLDataset.__getitem__
        tokenizer: transformers tokenizer (BERT-base-chinese)
        max_len: 最大序列长度 (微博文本通常<128)
    
    Returns:
        dict of tensors:
          - input_ids: (B, max_len)
          - attention_mask: (B, max_len)
          - emotion_label: (B,) — int tensor, 含-100
          - intent_label: (B,) — int tensor, 含-100
          - state_id: (B,) — int tensor
    """
    texts = [item["text"] for item in batch]
    
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    
    emotion_labels = torch.tensor([item["emotion_label"] for item in batch], dtype=torch.long)
    intent_labels = torch.tensor([item["intent_label"] for item in batch], dtype=torch.long)
    state_ids = torch.tensor([item["state_id"] for item in batch], dtype=torch.long)
    
    return {
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "emotion_label": emotion_labels,
        "intent_label": intent_labels,
        "state_id": state_ids,
    }
