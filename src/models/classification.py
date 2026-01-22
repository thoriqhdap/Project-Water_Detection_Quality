#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Water Quality Classification Models

Model untuk klasifikasi kualitas air.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Any
import timm


class WaterClassificationModel(nn.Module):
    """
    Water Quality Classification Model.
    
    Menggunakan pretrained backbone dari timm untuk klasifikasi kualitas air.
    """
    
    def __init__(
        self,
        model_name: str = "efficientnet_b2",
        num_classes: int = 4,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Create backbone from timm
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool='avg',
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        
        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, num_classes),
        )
        
        self._init_classifier()
    
    def _init_classifier(self):
        """Initialize classifier weights."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features without classification."""
        return self.backbone(x)
    
    def get_model_info(self) -> dict:
        """Return model information."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'backbone': self.model_name,
            'num_classes': self.num_classes,
            'feature_dim': self.feature_dim,
            'total_params': total_params,
            'trainable_params': trainable_params,
        }


# Alias untuk kompatibilitas dengan kode lama
class WaterQualityClassifier(WaterClassificationModel):
    """Alias for WaterClassificationModel (backward compatibility)."""
    pass


class ClassificationModel(WaterClassificationModel):
    """Alias for WaterClassificationModel (backward compatibility)."""
    pass


class SimpleClassifier(nn.Module):
    """Simple classifier using timm directly."""
    
    def __init__(
        self,
        model_name: str = "resnet18",
        num_classes: int = 4,
        pretrained: bool = True,
    ):
        super().__init__()
        
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


# ============================================================================
# FACTORY FUNCTIONS - Support multiple parameter names
# ============================================================================

def create_classifier(
    model_name: str = None,
    backbone: str = None,
    name: str = None,
    num_classes: int = 4,
    pretrained: bool = True,
    dropout_rate: float = 0.3,
    freeze_backbone: bool = False,
    simple: bool = False,
    **kwargs
) -> nn.Module:
    """
    Factory function to create classification model.
    
    Supports multiple parameter names for compatibility:
    - model_name
    - backbone  
    - name
    """
    # Determine model name from various possible parameters
    actual_model_name = model_name or backbone or name or "efficientnet_b2"
    
    if simple:
        return SimpleClassifier(
            model_name=actual_model_name,
            num_classes=num_classes,
            pretrained=pretrained,
        )
    
    return WaterClassificationModel(
        model_name=actual_model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate,
        freeze_backbone=freeze_backbone,
    )


# Alias functions for compatibility
def get_classifier(**kwargs) -> nn.Module:
    """Alias for create_classifier."""
    return create_classifier(**kwargs)


def build_classifier(**kwargs) -> nn.Module:
    """Alias for create_classifier."""
    return create_classifier(**kwargs)


def create_model(**kwargs) -> nn.Module:
    """Alias for create_classifier."""
    return create_classifier(**kwargs)


# ============================================================================
# MODEL REGISTRY
# ============================================================================

AVAILABLE_MODELS = [
    "efficientnet_b0",
    "efficientnet_b2", 
    "efficientnet_b4",
    "resnet18",
    "resnet34",
    "resnet50",
    "mobilenetv3_large_100",
    "convnext_tiny",
]


def get_available_models() -> List[str]:
    """Get list of available model names."""
    return AVAILABLE_MODELS.copy()


# ============================================================================
# TEST
# ============================================================================

if __name__ == "__main__":
    print("Testing classification models...")
    
    # Test WaterClassificationModel
    model1 = WaterClassificationModel(model_name="efficientnet_b2", num_classes=4, pretrained=False)
    x = torch.randn(2, 3, 260, 260)
    out1 = model1(x)
    print(f"✓ WaterClassificationModel: {out1.shape}")
    
    # Test WaterQualityClassifier (alias)
    model2 = WaterQualityClassifier(model_name="resnet18", num_classes=4, pretrained=False)
    x2 = torch.randn(2, 3, 224, 224)
    out2 = model2(x2)
    print(f"✓ WaterQualityClassifier: {out2.shape}")
    
    # Test create_classifier with different parameter names
    model3 = create_classifier(model_name="resnet34", num_classes=4, pretrained=False)
    out3 = model3(x2)
    print(f"✓ create_classifier(model_name=): {out3.shape}")
    
    model4 = create_classifier(backbone="resnet18", num_classes=4, pretrained=False)
    out4 = model4(x2)
    print(f"✓ create_classifier(backbone=): {out4.shape}")
    
    print("\n✓ All tests passed!")
