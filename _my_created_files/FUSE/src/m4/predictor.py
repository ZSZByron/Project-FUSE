"""
M4 Predictor Module - M1 Model Interface

Bridges M4 orchestration layer with M1 perception layer model.
Follows M4 architecture准则 - perception layer纯净, no emotion_vector forgery.
"""
from pathlib import Path
from typing import Dict, Optional, Tuple
import torch
from transformers import BertTokenizer

# Task 4 fix: Use correct import path from src/m1/
from src.m1.model import MTLBertModel


class Predictor:
    """
    M1 Model Predictor - interfaces M4 with M1 perception layer.

    Loads trained MTLBERT model and provides inference for emotion/intent classification.
    Follows M4准则 #1: 感知层纯净 - emotion_vector keeps None, no continuous vector forgery.

    Attributes:
        model: Loaded MTLBertModel
        tokenizer: BERT tokenizer
        max_seq_length: Maximum sequence length
        device: Torch device (cpu/cuda)
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        max_seq_length: int = 128,
        device: Optional[str] = None
    ):
        """
        Initialize predictor with trained M1 model.

        Args:
            model_path: Path to trained model checkpoint (default: models/4类粗粒度_final)
            max_seq_length: Maximum sequence length (default: 128)
            device: Device to load model on (default: auto-detect)
        """
        if model_path is None:
            # Default model path relative to FUSE root
            model_path = str(Path(__file__).parent.parent.parent / "models" / "4类粗粒度_final")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.max_seq_length = max_seq_length
        self.device = device

        # Load tokenizer
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")

        # Load model
        self.model = MTLBertModel.from_pretrained(model_path)
        self.model.to(device)
        self.model.eval()

    def predict(self, text: str) -> Dict[str, any]:
        """
        Run inference on input text.

        Args:
            text: Input text string

        Returns:
            Dict with prediction results:
            - emotion_probs: List of 6 emotion probabilities
            - intent_probs: List of 4 intent probabilities
            - emotion_id: Predicted emotion ID (0-5)
            - intent_id: Predicted intent ID (0-3)
            - emotion_label: Predicted emotion label
            - intent_label: Predicted intent label
            - confidence: Maximum confidence score
        """
        inputs = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt"
        )

        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                token_type_ids=inputs.get("token_type_ids", None)
            )

        emotion_logits = outputs["emotion_logits"]
        intent_logits = outputs["intent_logits"]

        # Get probabilities
        emotion_probs = torch.softmax(emotion_logits, dim=-1).cpu().numpy()[0]
        intent_probs = torch.softmax(intent_logits, dim=-1).cpu().numpy()[0]

        # Get predictions
        emotion_id = int(emotion_probs.argmax())
        intent_id = int(intent_probs.argmax())

        # Get confidence (max probability)
        confidence = float(max(emotion_probs.max(), intent_probs.max()))

        # Emotion labels (6 classes)
        emotion_labels = ["angry", "fear", "happy", "neutral", "sad", "surprise"]
        # Intent labels (4 classes)
        intent_labels = ["观点", "建议", "资讯", "表达"]

        return {
            "emotion_probs": emotion_probs.tolist(),
            "intent_probs": intent_probs.tolist(),
            "emotion_id": emotion_id,
            "intent_id": intent_id,
            "emotion_label": emotion_labels[emotion_id],
            "intent_label": intent_labels[intent_id],
            "confidence": confidence
        }

    def predict_batch(self, texts: list[str]) -> list[Dict]:
        """
        Run inference on batch of texts.

        Args:
            texts: List of input text strings

        Returns:
            List of prediction dictionaries
        """
        return [self.predict(text) for text in texts]