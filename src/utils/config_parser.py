"""
src/utils/config_parser.py
YAML configuration loader with deep merge support and validation.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class Config:
    """Dot-notation accessible config container."""

    def __init__(self, data: Dict[str, Any]):
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def to_dict(self) -> Dict[str, Any]:
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result

    def __repr__(self) -> str:
        return f"Config({self.to_dict()})"


def deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge override dict into base dict."""
    merged = base.copy()
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str, base_config_path: Optional[str] = None) -> Config:
    """
    Load a YAML config file, optionally merging with a base config.

    Args:
        config_path: Path to the primary config file.
        base_config_path: Path to base config (defaults auto-detected).

    Returns:
        Config object with dot-notation access.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Auto-detect base config in same directory
    if base_config_path is None:
        default_base = config_path.parent / "base_config.yaml"
        if default_base.exists():
            base_config_path = default_base

    # Load base config
    base_data: Dict = {}
    if base_config_path and Path(base_config_path).exists():
        with open(base_config_path, "r") as f:
            base_data = yaml.safe_load(f) or {}

    # Load primary config
    with open(config_path, "r") as f:
        primary_data = yaml.safe_load(f) or {}

    # Merge: primary overrides base
    merged = deep_merge(base_data, primary_data)

    # Resolve environment variable placeholders
    merged = _resolve_env_vars(merged)

    return Config(merged)


def _resolve_env_vars(data: Any) -> Any:
    """Replace ${ENV_VAR} placeholders with environment variable values."""
    if isinstance(data, str):
        if data.startswith("${") and data.endswith("}"):
            env_key = data[2:-1]
            return os.environ.get(env_key, data)
        return data
    elif isinstance(data, dict):
        return {k: _resolve_env_vars(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [_resolve_env_vars(item) for item in data]
    return data


def save_config(config: Config, output_path: str) -> None:
    """Save a Config object back to YAML."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        yaml.dump(config.to_dict(), f, default_flow_style=False, indent=2)
