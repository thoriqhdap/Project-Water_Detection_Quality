#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Custom Layers for Models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block."""
    
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        
        reduced = max(in_channels // reduction, 8)
        
        self.fc1 = nn.Conv2d(in_channels, reduced, 1)
        self.fc2 = nn.Conv2d(reduced, in_channels, 1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = F.adaptive_avg_pool2d(x, 1)
        scale = F.relu(self.fc1(scale), inplace=True)
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""
    
    def __init__(self, in_channels: int, reduction: int = 16):
        super().__init__()
        
        # Channel attention
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, 1),
        )
        
        # Spatial attention
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel attention
        ca = torch.sigmoid(self.channel_gate(x))
        x = x * ca
        
        # Spatial attention
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        spatial = torch.cat([avg_pool, max_pool], dim=1)
        sa = self.spatial_gate(spatial)
        
        return x * sa


class DropBlock2D(nn.Module):
    """DropBlock regularization."""
    
    def __init__(self, drop_prob: float = 0.1, block_size: int = 7):
        super().__init__()
        self.drop_prob = drop_prob
        self.block_size = block_size
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_prob == 0:
            return x
        
        # Get gamma (probability of dropping a unit)
        gamma = self._compute_gamma(x)
        
        # Sample mask
        mask = (torch.rand(x.shape[0], *x.shape[2:], device=x.device) < gamma).float()
        
        # Expand mask
        mask = mask.unsqueeze(1)
        mask = F.max_pool2d(
            mask, 
            kernel_size=(self.block_size, self.block_size),
            stride=(1, 1),
            padding=self.block_size // 2
        )
        mask = 1 - mask
        
        # Normalize
        normalize = mask.numel() / (mask.sum() + 1e-6)
        
        return x * mask * normalize
    
    def _compute_gamma(self, x: torch.Tensor) -> float:
        return self.drop_prob / (self.block_size ** 2)


class ConvBNReLU(nn.Module):
    """Conv + BatchNorm + ReLU block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        groups: int = 1,
        bias: bool = False
    ):
        super().__init__()
        
        self.conv = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=groups,
            bias=bias
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class DepthwiseSeparableConv(nn.Module):
    """Depthwise Separable Convolution."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1
    ):
        super().__init__()
        
        self.depthwise = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=1,
            bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


# Testing
if __name__ == "__main__":
    print("Testing custom layers...")
    
    x = torch.randn(2, 64, 32, 32)
    
    # Test SE
    se = SqueezeExcitation(64)
    out = se(x)
    print(f"SE: {x.shape} -> {out.shape}")
    
    # Test CBAM
    cbam = CBAM(64)
    out = cbam(x)
    print(f"CBAM: {x.shape} -> {out.shape}")
    
    # Test DropBlock
    db = DropBlock2D(0.1, 7)
    db.train()
    out = db(x)
    print(f"DropBlock: {x.shape} -> {out.shape}")
    
    # Test ConvBNReLU
    conv = ConvBNReLU(64, 128)
    out = conv(x)
    print(f"ConvBNReLU: {x.shape} -> {out.shape}")
    
    # Test DepthwiseSeparable
    dw = DepthwiseSeparableConv(64, 128)
    out = dw(x)
    print(f"DepthwiseSeparable: {x.shape} -> {out.shape}")
    
    print("\n✓ All layer tests passed!")