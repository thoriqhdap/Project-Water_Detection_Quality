#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Backbone Configurations and Utilities
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class BackboneConfig:
    """Configuration for a backbone."""
    name: str
    input_size: int
    feature_dim: int
    params_millions: float
    family: str


# Backbone configurations
BACKBONE_CONFIGS: Dict[str, BackboneConfig] = {
    # EfficientNet family
    "efficientnet_b0": BackboneConfig("efficientnet_b0", 224, 1280, 5.3, "efficientnet"),
    "efficientnet_b1": BackboneConfig("efficientnet_b1", 240, 1280, 7.8, "efficientnet"),
    "efficientnet_b2": BackboneConfig("efficientnet_b2", 260, 1408, 9.2, "efficientnet"),
    "efficientnet_b3": BackboneConfig("efficientnet_b3", 300, 1536, 12.0, "efficientnet"),
    "efficientnet_b4": BackboneConfig("efficientnet_b4", 380, 1792, 19.0, "efficientnet"),
    
    # ResNet family
    "resnet18": BackboneConfig("resnet18", 224, 512, 11.7, "resnet"),
    "resnet34": BackboneConfig("resnet34", 224, 512, 21.8, "resnet"),
    "resnet50": BackboneConfig("resnet50", 224, 2048, 25.6, "resnet"),
    "resnet101": BackboneConfig("resnet101", 224, 2048, 44.5, "resnet"),
    
    # MobileNet family
    "mobilenetv2_100": BackboneConfig("mobilenetv2_100", 224, 1280, 3.5, "mobilenet"),
    "mobilenetv3_small_100": BackboneConfig("mobilenetv3_small_100", 224, 576, 2.5, "mobilenet"),
    "mobilenetv3_large_100": BackboneConfig("mobilenetv3_large_100", 224, 960, 5.4, "mobilenet"),
    
    # ConvNeXt family
    "convnext_tiny": BackboneConfig("convnext_tiny", 224, 768, 28.6, "convnext"),
    "convnext_small": BackboneConfig("convnext_small", 224, 768, 50.2, "convnext"),
}


def get_backbone_config(name: str) -> Optional[BackboneConfig]:
    """Get backbone configuration by name."""
    return BACKBONE_CONFIGS.get(name.lower())


def get_backbones_by_family(family: str) -> List[str]:
    """Get all backbones in a family."""
    return [
        name for name, config in BACKBONE_CONFIGS.items()
        if config.family == family.lower()
    ]


def get_backbone_input_size(name: str) -> int:
    """Get optimal input size for backbone."""
    config = get_backbone_config(name)
    return config.input_size if config else 224


def get_lightweight_backbones() -> List[str]:
    """Get backbones suitable for edge deployment (<10M params)."""
    return [
        name for name, config in BACKBONE_CONFIGS.items()
        if config.params_millions < 10
    ]


def get_recommended_backbones() -> Dict[str, str]:
    """Get recommended backbones for different use cases."""
    return {
        "accuracy": "efficientnet_b3",
        "balanced": "efficientnet_b2",
        "speed": "mobilenetv3_large_100",
        "edge": "mobilenetv3_small_100",
        "transfer": "resnet34",
    }


def print_backbone_info():
    """Print information about all backbones."""
    print("\n" + "=" * 80)
    print("AVAILABLE BACKBONES")
    print("=" * 80)
    
    current_family = None
    
    for name, config in sorted(BACKBONE_CONFIGS.items(), key=lambda x: (x[1].family, x[0])):
        if config.family != current_family:
            current_family = config.family
            print(f"\n{config.family.upper()}:")
        
        print(f"  {name:25} | Input: {config.input_size:3}x{config.input_size:3} | "
              f"Features: {config.feature_dim:4} | Params: {config.params_millions:5.1f}M")
    
    print("\n" + "=" * 80)


# Testing
if __name__ == "__main__":
    print_backbone_info()
    
    print("\nRecommended backbones:")
    for use_case, backbone in get_recommended_backbones().items():
        config = get_backbone_config(backbone)
        print(f"  {use_case}: {backbone} ({config.params_millions}M params)")
    
    print("\nLightweight backbones (<10M):")
    for backbone in get_lightweight_backbones():
        config = get_backbone_config(backbone)
        print(f"  {backbone}: {config.params_millions}M params")