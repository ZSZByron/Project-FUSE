"""
M4 Response Orchestration Layer Configuration

Configuration dataclass for M4 response orchestration modules.
Follows the same pattern as M3Config in src/m3/config.py
"""
import json
import yaml
from dataclasses import dataclass
from typing import Dict, Set, Tuple, List, Optional, Union
from pathlib import Path


@dataclass
class M4Config:
    """
    M4 Response Orchestration Layer configuration dataclass.

    Loads configuration from m4_config.yaml and provides defaults.
    Follows M4 architecture准则 (6 red-line rules).

    Attributes:
        label_maps_path: Path to label_maps.json
        rules_path: Path to rules.yaml (for RuleEngine)
        cognitive_config_path: Path to cognitive_config.yaml (for M3)
        banned_keywords_path: Path to banned_keywords.yaml (for ConstitutionDefense)
        window_size: Sliding window size for dialog history (default: 10)
        max_sessions: Maximum in-memory sessions (default: 1000)
        session_ttl: Session TTL in seconds (default: 1800 = 30 minutes)
        llm_timeout: LLM API timeout in seconds (default: 30.0)
        llm_model: Default LLM model name (default: "glm-4-flash")
        llm_temperature: LLM temperature for classification (default: 0.1)
        enable_constitution_defense: Enable constitution defense module (default: True)
        enable_context_enrichment: Enable context enrichment (default: True)
        enable_rule_engine: Enable rule engine (default: True)
        version: Configuration version (default: "1.0")
    """
    # Config file paths (relative to src/m4/)
    label_maps_path: str = str(Path(__file__).parent.parent / "shared" / "label_maps.json")
    rules_path: str = str(Path(__file__).parent.parent / "m2" / "rules.yaml")
    cognitive_config_path: str = str(Path(__file__).parent.parent / "m3" / "cognitive_config.yaml")
    banned_keywords_path: str = "banned_keywords.yaml"

    # Window and memory settings
    window_size: int = 10
    max_sessions: int = 1000
    session_ttl: int = 1800  # 30 minutes

    # LLM settings
    llm_timeout: float = 30.0
    llm_model: str = "glm-4-flash"
    llm_temperature: float = 0.1

    # Module enable/disable flags
    enable_constitution_defense: bool = True
    enable_context_enrichment: bool = True
    enable_rule_engine: bool = True

    # Version
    version: str = "1.0"

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'M4Config':
        """
        Load configuration from YAML file.

        Args:
            yaml_path: Path to m4_config.yaml

        Returns:
            M4Config instance with values from YAML

        Raises:
            FileNotFoundError: If YAML file doesn't exist
            yaml.YAMLError: If YAML parsing fails
        """
        config_file = Path(yaml_path)
        if not config_file.exists():
            raise FileNotFoundError(
                f"M4 config file not found at {yaml_path}. "
                f"Ensure FUSE/src/m4/m4_config.yaml exists."
            )

        with open(config_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        return cls(
            label_maps_path=data.get('label_maps_path', cls.label_maps_path),
            rules_path=data.get('rules_path', cls.rules_path),
            cognitive_config_path=data.get('cognitive_config_path', cls.cognitive_config_path),
            banned_keywords_path=data.get('banned_keywords_path', cls.banned_keywords_path),
            window_size=data.get('window_size', cls.window_size),
            max_sessions=data.get('max_sessions', cls.max_sessions),
            session_ttl=data.get('session_ttl', cls.session_ttl),
            llm_timeout=data.get('llm_timeout', cls.llm_timeout),
            llm_model=data.get('llm_model', cls.llm_model),
            llm_temperature=data.get('llm_temperature', cls.llm_temperature),
            enable_constitution_defense=data.get('enable_constitution_defense', cls.enable_constitution_defense),
            enable_context_enrichment=data.get('enable_context_enrichment', cls.enable_context_enrichment),
            enable_rule_engine=data.get('enable_rule_engine', cls.enable_rule_engine),
            version=data.get('version', cls.version)
        )

    def validate_paths(self) -> Dict[str, bool]:
        """
        Validate that all referenced config files exist.

        Returns:
            Dict mapping path names to existence status
        """
        base = Path(__file__).parent
        paths = {
            'label_maps': (base / self.label_maps_path).resolve(),
            'rules': (base / self.rules_path).resolve(),
            'cognitive_config': (base / self.cognitive_config_path).resolve(),
            'banned_keywords': (base / self.banned_keywords_path).resolve()
        }

        return {name: path.exists() for name, path in paths.items()}