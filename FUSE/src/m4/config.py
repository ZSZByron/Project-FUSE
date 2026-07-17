"""
M4 Orchestration Layer Configuration

Configuration dataclass for M4 API and pipeline settings.
Loads settings from YAML with environment variable overrides.
"""
import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class M4Config:
    """
    M4 Orchestration Layer configuration.

    Loads from FUSE/configs/m4_config.yaml with environment variable
    override support for API keys.

    Attributes:
        mock_mode: Use mock backends instead of real models
        pipeline_timeout: Overall pipeline timeout in seconds
        llm_timeout: LLM API call timeout in seconds
        llm_max_retries: Maximum retries for LLM API calls
        api_host: FastAPI server host
        api_port: FastAPI server port
        gradio_port: Gradio UI port
        label_maps_path: Path to label_maps.json
        rules_path: Path to routing rules YAML
        cognitive_config_path: Path to M3 cognitive config YAML
        banned_keywords_path: Path to banned keywords list
        llm_model: Primary LLM model name
        llm_fallback_model: Fallback LLM model name
        circuit_breaker_threshold: Failures before circuit breaker opens
        circuit_breaker_reset_timeout: Seconds before circuit breaker resets
        session_ttl: Session time-to-live in seconds
        max_sessions: Maximum in-memory sessions
        uvicorn_workers: Number of Uvicorn worker processes
        api_key: API key (env var takes precedence over YAML)
        m4_api_key_env: Environment variable name for API key
        model_weights_path: Path to model weights directory
    """
    mock_mode: bool = True
    pipeline_timeout: float = 45.0
    llm_timeout: float = 10.0
    llm_max_retries: int = 3
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    gradio_port: int = 7860
    label_maps_path: str = ""
    rules_path: str = ""
    cognitive_config_path: str = ""
    banned_keywords_path: str = ""
    llm_model: str = "glm-4-flash"
    llm_fallback_model: str = "glm-4-air"
    circuit_breaker_threshold: int = 5
    circuit_breaker_reset_timeout: int = 60
    session_ttl: int = 1800
    max_sessions: int = 1000
    uvicorn_workers: int = 1
    api_key: str = ""
    m4_api_key_env: str = "M4_API_KEY"
    model_weights_path: str = ""

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'M4Config':
        """
        Load configuration from YAML file.

        Config paths in YAML are relative to the FUSE/ root directory.
        API key优先从环境变量读取，YAML值作为后备。

        Args:
            yaml_path: Path to m4_config.yaml (typically FUSE/configs/m4_config.yaml)

        Returns:
            M4Config instance with YAML values, environment overrides, or defaults
        """
        yaml_file = Path(yaml_path)
        if not yaml_file.exists():
            return cls()

        with open(yaml_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        if data is None:
            return cls()

        # Resolve relative paths against FUSE/ root directory
        # yaml_path = "src/shared/m4_config.yaml"
        # .parent → "src/shared" → .parent → "src" → .parent → "FUSE/"
        config_dir = Path(yaml_path).resolve().parent.parent.parent  # FUSE/

        def resolve(key: str, default: str) -> str:
            relative = data.get(key, default)
            if relative:
                return str(config_dir / relative)
            return ""

        # API key: environment variable takes precedence over YAML value
        api_key_env = data.get('m4_api_key_env', 'M4_API_KEY')
        api_key = os.getenv(api_key_env, data.get('api_key', ''))

        return cls(
            mock_mode=data.get('mock_mode', True),
            pipeline_timeout=data.get('pipeline_timeout', 45.0),
            llm_timeout=data.get('llm_timeout', 10.0),
            llm_max_retries=data.get('llm_max_retries', 3),
            api_host=data.get('api_host', '127.0.0.1'),
            api_port=data.get('api_port', 8000),
            gradio_port=data.get('gradio_port', 7860),
            label_maps_path=resolve('label_maps_path', 'src/shared/label_maps.json'),
            rules_path=resolve('rules_path', 'src/shared/rules.yaml'),
            cognitive_config_path=resolve('cognitive_config_path', 'src/shared/cognitive_config.yaml'),
            banned_keywords_path=resolve('banned_keywords_path', 'src/shared/banned_keywords.yaml'),
            llm_model=data.get('llm_model', 'glm-4-flash'),
            llm_fallback_model=data.get('llm_fallback_model', 'glm-4-air'),
            circuit_breaker_threshold=data.get('circuit_breaker_threshold', 5),
            circuit_breaker_reset_timeout=data.get('circuit_breaker_reset_timeout', 60),
            session_ttl=data.get('session_ttl', 1800),
            max_sessions=data.get('max_sessions', 1000),
            uvicorn_workers=data.get('uvicorn_workers', 1),
            api_key=api_key,
            m4_api_key_env=api_key_env,
            model_weights_path=resolve('model_weights_path', ''),
        )
