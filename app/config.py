#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""App Configuration"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ModelConfig:
    seg_checkpoint: str = "checkpoints/segmentation/best_model.pth"
    seg_architecture: str = "unet"
    seg_encoder: str = "resnet34"
    seg_input_size: int = 512
    seg_threshold: float = 0.5
    cls_checkpoint: str = "checkpoints/classification/best_model.pth"
    cls_backbone: str = "efficientnet_b2"
    cls_input_size: int = 260
    cls_num_classes: int = 4


@dataclass
class AppConfig:
    app_name: str = "Water Quality Analyzer"
    app_version: str = "1.0.0"
    app_description: str = "AI-powered water quality analysis from images"
    base_dir: Path = field(default_factory=lambda: Path(__file__).parent.parent)
    assets_dir: Path = field(default_factory=lambda: Path(__file__).parent / "assets")
    sample_images_dir: Path = field(default_factory=lambda: Path(__file__).parent / "assets" / "sample_images")
    model: ModelConfig = field(default_factory=ModelConfig)
    max_upload_size_mb: int = 10
    supported_formats: List[str] = field(default_factory=lambda: ["jpg", "jpeg", "png", "webp", "bmp"])
    class_names: List[str] = field(default_factory=lambda: ["Clean", "Slightly Polluted", "Polluted", "Severely Polluted"])
    class_colors: Dict[str, str] = field(default_factory=lambda: {
        "Clean": "#28a745", "Slightly Polluted": "#ffc107",
        "Polluted": "#fd7e14", "Severely Polluted": "#dc3545",
    })
    class_descriptions: Dict[str, str] = field(default_factory=lambda: {
        "Clean": "Water appears clear with no visible contamination.",
        "Slightly Polluted": "Minor contamination detected. May require basic treatment.",
        "Polluted": "Significant contamination visible. Not safe without treatment.",
        "Severely Polluted": "Heavy contamination. Requires extensive treatment.",
    })
    min_water_ratio: float = 0.05


config = AppConfig()
def get_config() -> AppConfig:
    return config