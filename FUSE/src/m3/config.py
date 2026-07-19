"""
M3 Cognitive Layer Configuration

Configuration dataclass for M3 cognitive modules.
Follows the same pattern as RoutingConfig in src/m2/state_matcher.py
"""
import json
import yaml
from dataclasses import dataclass
from typing import Dict, Set, Tuple, List, Optional, Union
from pathlib import Path


@dataclass
class M3Config:
    """
    M3 Cognitive Layer configuration dataclass.

    Loads and validates coarse-grained label mappings from label_maps.json.
    Provides YAML configuration support with fallback to defaults.

    Attributes:
        label_maps_path: Path to label_maps.json (唯一标签映射源)
        window_size: Sliding window size for dialog history (default: 10)
        max_sessions: Maximum in-memory sessions (default: 1000)
        llm_timeout: LLM API timeout in seconds (default: 30.0)
        llm_model: Default LLM model name (default: "glm-4-flash")
        llm_temperature: LLM temperature for classification (default: 0.1)
        enable_context: Enable context enrichment module (default: True)
        enable_intent_decomposition: Enable intent decomposition (default: True)
        enable_emotion_trend_analysis: Enable emotion trend analysis (default: True)
        version: Configuration version (default: "1.0")

    Label mapping attributes (loaded from label_maps.json):
        coarse_emotion_list: List of 3 emotions ["正面", "中性", "负面"]
        coarse_intent_list: List of 5 intents ["投诉", "咨询", "建议", "表扬", "其它"]
        coarse_emotion2id: Dict mapping emotions to IDs
        coarse_intent2id: Dict mapping intents to IDs
    """
    # Config file paths
    label_maps_path: str = "../../shared/label_maps.json"

    # Window and memory settings
    window_size: int = 10
    max_sessions: int = 1000

    # LLM settings
    llm_timeout: float = 30.0
    llm_model: str = "glm-4-flash"
    llm_temperature: float = 0.1

    # Module enable/disable flags
    enable_context: bool = True
    enable_intent_decomposition: bool = True
    enable_emotion_trend_analysis: bool = True

    # Version
    version: str = "1.0"

    # Label mappings (loaded from label_maps.json)
    # These are set in __post_init__ and must not be None after initialization
    coarse_emotion_list: Optional[List[str]] = None
    coarse_intent_list: Optional[List[str]] = None
    coarse_emotion2id: Optional[Dict[str, int]] = None
    coarse_intent2id: Optional[Dict[str, int]] = None

    def __post_init__(self):
        """
        Load label_maps.json and validate coarse-grained configuration.

        Raises:
            AssertionError: If coarse-grained config is invalid
            FileNotFoundError: If label_maps.json doesn't exist
        """
        label_maps_file = Path(self.label_maps_path)
        if not label_maps_file.exists():
            raise FileNotFoundError(
                f"label_maps.json not found at {self.label_maps_path}. "
                f"Ensure FUSE/configs/label_maps.json exists."
            )

        with open(self.label_maps_path, 'r', encoding='utf-8') as f:
            label_maps = json.load(f)

        # Load coarse-grained configurations (强制读取粗粒度)
        object.__setattr__(self, 'coarse_emotion_list', label_maps["coarse_emotion_list"])
        object.__setattr__(self, 'coarse_intent_list', label_maps["coarse_intent_list"])
        object.__setattr__(self, 'coarse_emotion2id', label_maps["coarse_emotion2id"])
        object.__setattr__(self, 'coarse_intent2id', label_maps["coarse_intent2id"])

        # Type assertions for Pyright (values are guaranteed to be set above)
        assert self.coarse_emotion_list is not None
        assert self.coarse_intent_list is not None
        assert self.coarse_emotion2id is not None
        assert self.coarse_intent2id is not None

        # 强制断言：验证粗粒度配置
        assert len(self.coarse_emotion_list) == 3, (
            f"Expected 3 coarse emotions (正面/中性/负面), "
            f"got {len(self.coarse_emotion_list)}: {self.coarse_emotion_list}"
        )
        assert "负面" in self.coarse_emotion2id, (
            "coarse_emotion2id missing '负面' key. "
            "Ensure label_maps.json uses coarse-grained keys."
        )
        assert len(self.coarse_intent_list) == 5, (
            f"Expected 5 coarse intents (投诉/咨询/建议/表扬/其它), "
            f"got {len(self.coarse_intent_list)}: {self.coarse_intent_list}"
        )
        assert "投诉" in self.coarse_intent2id, (
            "coarse_intent2id missing '投诉' key. "
            "Ensure label_maps.json uses coarse-grained keys."
        )

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'M3Config':
        """
        Load configuration from YAML file.

        Follows the same pattern as RoutingConfig.from_yaml() in src/m2/state_matcher.py

        Args:
            yaml_path: Path to cognitive_config.yaml

        Returns:
            M3Config instance with values from YAML (or defaults if missing)

        Note:
            If YAML file doesn't exist, returns M3Config() with default values
        """
        yaml_file = Path(yaml_path)
        if not yaml_file.exists():
            # Fallback to defaults (same pattern as RoutingConfig)
            return cls()

        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        # Extract values with defaults if keys are missing
        # Resolve label_maps_path relative to the YAML file location (not CWD)
        raw_label_path = data.get('label_maps_path', 'src/shared/label_maps.json')
        label_maps_resolved = str(
            Path(yaml_path).resolve().parent.parent.parent / raw_label_path
        )

        return cls(
            label_maps_path=label_maps_resolved,
            window_size=data.get('window_size', 10),
            max_sessions=data.get('max_sessions', 1000),
            llm_timeout=data.get('llm_timeout', 30.0),
            llm_model=data.get('llm_model', 'glm-4-flash'),
            llm_temperature=data.get('llm_temperature', 0.1),
            enable_context=data.get('enable_context', True),
            enable_intent_decomposition=data.get('enable_intent_decomposition', True),
            enable_emotion_trend_analysis=data.get('enable_emotion_trend_analysis', True),
            version=data.get('version', '1.0')
        )
