"""
FUSE多任务学习模型 - BERT双头架构
共享BERT编码器 + 情感分类头 + 意图分类头
"""

import torch  # 导入PyTorch深度学习框架
import torch.nn as nn  # 导入神经网络模块（Linear, Dropout等）
from transformers import BertModel, BertPreTrainedModel  # 导入BERT模型基类
from typing import Dict, Tuple, Optional  # 导入类型注解工具


class MTLBertModel(BertPreTrainedModel):
    """
    多任务BERT模型 - 情感分类 + 意图分类

    架构：
        BERT-base-chinese (共享编码器)
        ├── 情感分类头 (6类: angry/fear/happy/neutral/sad/surprise)
        └── 意图分类头 (4类: 观点/建议/资讯/表达)
    """

    def __init__(self, config, num_emotions: int = 6, num_intents: int = 4, vocab_size: Optional[int] = None,
                 classifier_dropout: float = 0.2, bert_dropout: float = 0.1):
        """
        Args:
            config: BERT配置
            num_emotions: 情感类别数 (默认6)
            num_intents: 意图类别数 (默认4)
            vocab_size: 词汇表大小（强制覆盖，确保与中文BERT一致）
            classifier_dropout: 分类头dropout率 (默认0.2)
            bert_dropout: BERT内部dropout率 (默认0.1)
        """
        if vocab_size is not None:
            config.vocab_size = vocab_size

        if bert_dropout != 0.1:
            config.hidden_dropout_prob = bert_dropout
            config.attention_probs_dropout_prob = bert_dropout
        else:
            config.hidden_dropout_prob = config.hidden_dropout_prob or 0.1
            config.attention_probs_dropout_prob = config.attention_probs_dropout_prob or 0.1

        super().__init__(config)  # 调用父类BertPreTrainedModel的初始化方法
        self.num_emotions = num_emotions  # 保存情感类别数
        self.num_intents = num_intents  # 保存意图类别数

        self.bert = BertModel(config)

        self.emotion_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(config.hidden_size, num_emotions)
        )

        self.intent_classifier = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.ReLU(),
            nn.Dropout(classifier_dropout),
            nn.Linear(config.hidden_size, num_intents)
        )

        self.post_init()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播（纯推理）

        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)

        Returns:
            dict包含:
                - emotion_logits: (batch_size, num_emotions)
                - intent_logits: (batch_size, num_intents)
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        pooled_output = outputs.pooler_output

        emotion_logits = self.emotion_classifier(pooled_output)
        intent_logits = self.intent_classifier(pooled_output)

        return {
            "emotion_logits": emotion_logits,
            "intent_logits": intent_logits,
        }


def create_model(model_name: str = "bert-base-chinese",
                num_emotions: int = 6,
                num_intents: int = 4,
                device: Optional[str] = None,
                classifier_dropout: float = 0.2,
                bert_dropout: float = 0.1) -> MTLBertModel:
    """
    创建MTL模型实例  # 工厂函数说明

    Args:
        model_name: HuggingFace模型名称
        num_emotions: 情感类别数
        num_intents: 意图类别数
        device: 设备 ('cuda', 'cpu', 或None自动检测)
        classifier_dropout: 分类头dropout率 (默认0.2)
        bert_dropout: BERT内部dropout率 (默认0.1)

    Returns:
        MTLBertModel实例
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MTLBertModel.from_pretrained(
        model_name,
        num_emotions=num_emotions,
        num_intents=num_intents,
        classifier_dropout=classifier_dropout,
        bert_dropout=bert_dropout,
        vocab_size=21128 if model_name == "bert-base-chinese" else None,
    )

    model = model.to(device)  # 将模型移到目标设备（GPU/CPU）
    return model  # 返回准备就绪的模型


if __name__ == "__main__":  # 脚本直接运行时执行测试代码
    # 测试模型
    print("Testing MTLBertModel...")  # 打印测试开始信息

    model = create_model()  # 使用默认参数创建模型
    print(f"Model device: {next(model.parameters()).device}")  # 打印模型所在设备

    batch_size = 4
    seq_len = 128
    input_ids = torch.randint(0, 21128, (batch_size, seq_len)).to(model.device)
    attention_mask = torch.ones_like(input_ids)

    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert 'emotion_logits' in outputs, f'Missing emotion_logits, got: {list(outputs.keys())}'
    assert 'intent_logits' in outputs, f'Missing intent_logits, got: {list(outputs.keys())}'
    assert 'loss' not in outputs, f'loss should not be in output, got: {list(outputs.keys())}'
    print(f"Emotion logits shape: {outputs['emotion_logits'].shape}")
    print(f"Intent logits shape: {outputs['intent_logits'].shape}")
    print("PASS: forward() returns only logits")
    print("Model test passed!")
