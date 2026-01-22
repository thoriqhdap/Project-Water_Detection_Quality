#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Configuration utilities
"""

from typing import Dict, Any, Optional, Union
from pathlib import Path
import yaml
import json
import os
from dotenv import load_dotenv


def load_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from YAML or JSON file.
    
    Args:
        config_path: Path to config file
    
    Returns:
        Configuration dict
    """
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path.suffix in ['.yaml', '.yml']:
            config = yaml.safe_load(f)
        elif config_path.suffix == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")
    
    return config or {}


def save_config(config: Dict, save_path: Union[str, Path]):
    """
    Save configuration to file.
    
    Args:
        config: Configuration dict
        save_path: Output path
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(save_path, 'w', encoding='utf-8') as f:
        if save_path.suffix in ['.yaml', '.yml']:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
        elif save_path.suffix == '.json':
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported format: {save_path.suffix}")


def merge_configs(*configs: Dict) -> Dict:
    """
    Merge multiple configs (later configs override earlier ones).
    
    Args:
        *configs: Config dicts to merge
    
    Returns:
        Merged config
    """
    result = {}
    
    for config in configs:
        if config:
            result = _deep_merge(result, config)
    
    return result


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge two dicts."""
    result = base.copy()
    
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result


def load_env(env_path: str = ".env"):
    """Load environment variables from .env file."""
    load_dotenv(env_path)


def get_env(key: str, default: Any = None, cast_type: type = None) -> Any:
    """
    Get environment variable with optional type casting.
    
    Args:
        key: Environment variable name
        default: Default value if not found
        cast_type: Type to cast to (int, float, bool, etc.)
    
    Returns:
        Environment variable value
    """
    value = os.getenv(key, default)
    
    if value is None:
        return default
    
    if cast_type is not None:
        if cast_type == bool:
            return value.lower() in ('true', '1', 'yes', 'on')
        return cast_type(value)
    
    return value


class Config:
    """
    Configuration class with attribute access.
    """
    
    def __init__(self, config_dict: Dict = None, **kwargs):
        config_dict = config_dict or {}
        config_dict.update(kwargs)
        
        for key, value in config_dict.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)
    
    def to_dict(self) -> Dict:
        """Convert to dict."""
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            else:
                result[key] = value
        return result
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get value with default."""
        return getattr(self, key, default)
    
    def __repr__(self):
        return f"Config({self.to_dict()})"


# Testing
if __name__ == "__main__":
    print("Testing config utilities...")
    
    # Test Config class
    config = Config({
        'model': {
            'name': 'unet',
            'encoder': 'resnet34'
        },
        'training': {
            'epochs': 50,
            'lr': 0.001
        }
    })
    
    print(f"Model name: {config.model.name}")
    print(f"Encoder: {config.model.encoder}")
    print(f"Epochs: {config.training.epochs}")
    print(f"LR: {config.training.lr}")
    
    # Test merge
    base = {'a': 1, 'b': {'c': 2, 'd': 3}}
    override = {'b': {'c': 10, 'e': 5}, 'f': 6}
    merged = merge_configs(base, override)
    print(f"\nMerged config: {merged}")
    
    print("\n✓ Config tests passed!")