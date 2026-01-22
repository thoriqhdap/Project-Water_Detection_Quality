#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Water Segmentation Models

Menggunakan segmentation_models_pytorch library.
Supports: U-Net, U-Net++, DeepLabV3+, FPN, PSPNet, dll.
"""

from typing import Dict, List, Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


# ============================================================================
# MODEL FACTORY
# ============================================================================

def create_segmentation_model(
    architecture: str = "unet",
    encoder_name: str = "resnet34",
    encoder_weights: str = "imagenet",
    in_channels: int = 3,
    num_classes: int = 1,
    activation: Optional[str] = None
) -> nn.Module:
    """
    Factory function untuk membuat segmentation model.
    
    Args:
        architecture: 'unet', 'unetplusplus', 'deeplabv3plus', 'fpn', 'pspnet', 'manet', 'linknet', 'pan'
        encoder_name: 'resnet34', 'resnet50', 'efficientnet-b2', 'mobilenet_v2', dll.
        encoder_weights: 'imagenet' atau None
        in_channels: Input channels (3 untuk RGB)
        num_classes: Output classes (1 untuk binary segmentation)
        activation: 'sigmoid', 'softmax', atau None (raw logits)
    
    Returns:
        PyTorch model
    """
    arch = architecture.lower().replace("-", "").replace("_", "")
    
    model_kwargs = {
        "encoder_name": encoder_name,
        "encoder_weights": encoder_weights,
        "in_channels": in_channels,
        "classes": num_classes,
        "activation": activation,
    }
    
    if arch == "unet":
        model = smp.Unet(**model_kwargs)
    elif arch in ["unetplusplus", "unet++"]:
        model = smp.UnetPlusPlus(**model_kwargs)
    elif arch in ["deeplabv3plus", "deeplabv3+"]:
        model = smp.DeepLabV3Plus(**model_kwargs)
    elif arch == "deeplabv3":
        model = smp.DeepLabV3(**model_kwargs)
    elif arch == "fpn":
        model = smp.FPN(**model_kwargs)
    elif arch == "pspnet":
        model = smp.PSPNet(**model_kwargs)
    elif arch == "pan":
        model = smp.PAN(**model_kwargs)
    elif arch == "linknet":
        model = smp.Linknet(**model_kwargs)
    elif arch == "manet":
        model = smp.MAnet(**model_kwargs)
    else:
        raise ValueError(f"Unknown architecture: {architecture}. "
                        f"Supported: unet, unetplusplus, deeplabv3plus, fpn, pspnet, pan, linknet, manet")
    
    return model


# ============================================================================
# WATER SEGMENTATION MODEL WRAPPER
# ============================================================================

class WaterSegmentationModel(nn.Module):
    """
    Wrapper class untuk water segmentation model.
    
    Features:
    - Easy model creation with various architectures
    - Inference utilities (predict, predict_with_tta)
    - Encoder freezing for transfer learning
    - Parameter counting
    """
    
    def __init__(
        self,
        architecture: str = "unet",
        encoder_name: str = "resnet34",
        encoder_weights: str = "imagenet",
        num_classes: int = 1,
        activation: Optional[str] = None,
        freeze_encoder: bool = False
    ):
        """
        Initialize water segmentation model.
        
        Args:
            architecture: Model architecture
            encoder_name: Encoder backbone
            encoder_weights: Pretrained weights
            num_classes: Number of classes (1 for binary)
            activation: Final activation
            freeze_encoder: Whether to freeze encoder weights
        """
        super().__init__()
        
        self.architecture = architecture
        self.encoder_name = encoder_name
        self.num_classes = num_classes
        
        # Create model
        self.model = create_segmentation_model(
            architecture=architecture,
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=3,
            num_classes=num_classes,
            activation=activation
        )
        
        # Freeze encoder if requested
        if freeze_encoder:
            self.freeze_encoder()
    
    def freeze_encoder(self):
        """Freeze encoder weights for transfer learning."""
        for param in self.model.encoder.parameters():
            param.requires_grad = False
        print(f"✓ Encoder '{self.encoder_name}' frozen")
    
    def unfreeze_encoder(self):
        """Unfreeze encoder weights."""
        for param in self.model.encoder.parameters():
            param.requires_grad = True
        print(f"✓ Encoder '{self.encoder_name}' unfrozen")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.model(x)
    
    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        threshold: float = 0.5,
        return_prob: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Inference with sigmoid and thresholding.
        
        Args:
            x: Input tensor (B, C, H, W)
            threshold: Threshold for binary mask
            return_prob: Whether to also return probability map
        
        Returns:
            Binary mask (B, 1, H, W), optionally with probability map
        """
        self.eval()
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        mask = (probs > threshold).float()
        
        if return_prob:
            return mask, probs
        return mask
    
    @torch.no_grad()
    def predict_with_tta(
        self,
        x: torch.Tensor,
        threshold: float = 0.5
    ) -> torch.Tensor:
        """
        Predict with test-time augmentation.
        
        Averages predictions from:
        - Original
        - Horizontal flip
        - Vertical flip
        
        Args:
            x: Input tensor (B, C, H, W)
            threshold: Threshold for binary mask
        
        Returns:
            Binary mask (B, 1, H, W)
        """
        self.eval()
        
        # Original
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        
        # Horizontal flip
        x_hflip = torch.flip(x, dims=[3])
        logits_hflip = self.forward(x_hflip)
        probs_hflip = torch.flip(torch.sigmoid(logits_hflip), dims=[3])
        
        # Vertical flip
        x_vflip = torch.flip(x, dims=[2])
        logits_vflip = self.forward(x_vflip)
        probs_vflip = torch.flip(torch.sigmoid(logits_vflip), dims=[2])
        
        # Average
        probs_avg = (probs + probs_hflip + probs_vflip) / 3.0
        mask = (probs_avg > threshold).float()
        
        return mask
    
    def get_encoder_params(self):
        """Get encoder parameters (for differential learning rate)."""
        return self.model.encoder.parameters()
    
    def get_decoder_params(self):
        """Get decoder parameters."""
        params = list(self.model.decoder.parameters())
        if hasattr(self.model, 'segmentation_head'):
            params += list(self.model.segmentation_head.parameters())
        return params
    
    def count_parameters(self) -> Dict[str, int]:
        """Count model parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        encoder = sum(p.numel() for p in self.model.encoder.parameters())
        decoder = sum(p.numel() for p in self.model.decoder.parameters())
        
        return {
            "total": total,
            "trainable": trainable,
            "encoder": encoder,
            "decoder": decoder,
        }
    
    def get_model_info(self) -> Dict:
        """Get model information."""
        params = self.count_parameters()
        return {
            "architecture": self.architecture,
            "encoder": self.encoder_name,
            "num_classes": self.num_classes,
            "total_params": params["total"],
            "trainable_params": params["trainable"],
            "encoder_params": params["encoder"],
            "decoder_params": params["decoder"],
        }


# ============================================================================
# LIGHTWEIGHT MODEL (for edge deployment)
# ============================================================================

class LightweightSegmentation(nn.Module):
    """
    Lightweight segmentation model untuk edge deployment.
    Uses MobileNetV2 encoder dengan decoder ringan.
    """
    
    def __init__(
        self,
        encoder_name: str = "mobilenet_v2",
        num_classes: int = 1
    ):
        super().__init__()
        
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            activation=None,
            decoder_channels=(128, 64, 32, 16),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
    
    @torch.no_grad()
    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        self.eval()
        logits = self.forward(x)
        probs = torch.sigmoid(logits)
        return (probs > threshold).float()


# ============================================================================
# UTILITIES
# ============================================================================

def get_available_encoders() -> List[str]:
    """Get list of available encoder names."""
    return smp.encoders.get_encoder_names()


def get_available_architectures() -> List[str]:
    """Get list of available architectures."""
    return [
        "unet", "unetplusplus", "deeplabv3", "deeplabv3plus",
        "fpn", "pspnet", "pan", "linknet", "manet"
    ]


def print_model_summary(model: nn.Module, input_size: Tuple[int, ...] = (1, 3, 512, 512)):
    """Print model summary."""
    print("=" * 60)
    print("MODEL SUMMARY")
    print("=" * 60)
    
    if hasattr(model, 'get_model_info'):
        info = model.get_model_info()
        for key, value in info.items():
            if isinstance(value, int) and value > 1000:
                print(f"  {key}: {value:,}")
            else:
                print(f"  {key}: {value}")
    else:
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total parameters: {total:,}")
        print(f"  Trainable: {trainable:,}")
    
    # Test forward pass
    device = next(model.parameters()).device
    x = torch.randn(input_size).to(device)
    
    with torch.no_grad():
        output = model(x)
    
    print(f"\n  Input shape: {input_size}")
    print(f"  Output shape: {tuple(output.shape)}")
    print("=" * 60)


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Testing Segmentation Models...")
    print("=" * 60)
    
    # Test 1: U-Net with ResNet34
    print("\n1. U-Net + ResNet34:")
    model = WaterSegmentationModel(
        architecture="unet",
        encoder_name="resnet34",
        encoder_weights="imagenet"
    )
    
    info = model.get_model_info()
    print(f"   Total params: {info['total_params']:,}")
    print(f"   Trainable: {info['trainable_params']:,}")
    
    x = torch.randn(2, 3, 512, 512)
    with torch.no_grad():
        output = model(x)
    print(f"   Input: {x.shape} -> Output: {output.shape}")
    
    # Test prediction
    mask, probs = model.predict(x, return_prob=True)
    print(f"   Mask shape: {mask.shape}, Probs range: [{probs.min():.3f}, {probs.max():.3f}]")
    
    # Test 2: DeepLabV3+ with ResNet50
    print("\n2. DeepLabV3+ + ResNet50:")
    model2 = WaterSegmentationModel(
        architecture="deeplabv3plus",
        encoder_name="resnet50"
    )
    
    info2 = model2.get_model_info()
    print(f"   Total params: {info2['total_params']:,}")
    
    with torch.no_grad():
        output2 = model2(x)
    print(f"   Input: {x.shape} -> Output: {output2.shape}")
    
    # Test 3: Lightweight model
    print("\n3. Lightweight (MobileNetV2):")
    model3 = LightweightSegmentation()
    
    total_params = sum(p.numel() for p in model3.parameters())
    print(f"   Total params: {total_params:,}")
    
    with torch.no_grad():
        output3 = model3(x)
    print(f"   Input: {x.shape} -> Output: {output3.shape}")
    
    # Test 4: Factory function
    print("\n4. Factory function:")
    model4 = create_segmentation_model(
        architecture="fpn",
        encoder_name="efficientnet-b2"
    )
    print(f"   FPN + EfficientNet-B2 created successfully")
    
    # List available options
    print("\n5. Available architectures:")
    print(f"   {get_available_architectures()}")
    
    print("\n6. Some available encoders:")
    encoders = get_available_encoders()[:10]
    print(f"   {encoders} ... (total: {len(get_available_encoders())})")
    
    print("\n" + "=" * 60)
    print("✓ All segmentation model tests passed!")