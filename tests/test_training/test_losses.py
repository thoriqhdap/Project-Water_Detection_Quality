#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for Loss Functions
"""

import pytest
import torch

from src.training.losses import (
    DiceLoss,
    FocalLoss,
    CombinedSegmentationLoss,
    get_segmentation_loss,
    get_classification_loss,
)


class TestDiceLoss:
    """Tests for Dice Loss."""
    
    def test_perfect_prediction(self, device):
        """Test loss is 0 for perfect prediction."""
        pred = torch.ones(1, 1, 64, 64).to(device)
        target = torch.ones(1, 1, 64, 64).to(device)
        
        loss_fn = DiceLoss()
        loss = loss_fn(pred, target)
        
        assert loss.item() < 0.01  # Should be close to 0
    
    def test_opposite_prediction(self, device):
        """Test loss is high for opposite prediction."""
        pred = torch.ones(1, 1, 64, 64).to(device)
        target = torch.zeros(1, 1, 64, 64).to(device)
        
        loss_fn = DiceLoss()
        loss = loss_fn(pred, target)
        
        assert loss.item() > 0.9  # Should be close to 1
    
    def test_loss_range(self, device):
        """Test loss is in valid range."""
        pred = torch.rand(2, 1, 64, 64).to(device)
        target = torch.randint(0, 2, (2, 1, 64, 64)).float().to(device)
        
        loss_fn = DiceLoss()
        loss = loss_fn(pred, target)
        
        assert 0 <= loss.item() <= 1


class TestFocalLoss:
    """Tests for Focal Loss."""
    
    def test_forward(self, device):
        """Test forward pass."""
        pred = torch.randn(2, 4).to(device)  # 4 classes
        target = torch.tensor([0, 1]).to(device)
        
        loss_fn = FocalLoss(alpha=1.0, gamma=2.0)
        loss = loss_fn(pred, target)
        
        assert loss.item() >= 0
    
    def test_gamma_effect(self, device):
        """Test gamma parameter effect."""
        pred = torch.randn(10, 4).to(device)
        target = torch.randint(0, 4, (10,)).to(device)
        
        loss_g0 = FocalLoss(gamma=0.0)(pred, target)
        loss_g2 = FocalLoss(gamma=2.0)(pred, target)
        
        # Both should be valid losses
        assert loss_g0.item() >= 0
        assert loss_g2.item() >= 0


class TestCombinedSegmentationLoss:
    """Tests for Combined Segmentation Loss."""
    
    def test_forward(self, device):
        """Test forward pass."""
        pred = torch.randn(2, 1, 64, 64).to(device)
        target = torch.randint(0, 2, (2, 1, 64, 64)).float().to(device)
        
        loss_fn = CombinedSegmentationLoss(
            bce_weight=0.5,
            dice_weight=0.5,
        )
        loss = loss_fn(pred, target)
        
        assert loss.item() >= 0
    
    def test_weight_balance(self, device):
        """Test weight balancing."""
        pred = torch.randn(2, 1, 64, 64).to(device)
        target = torch.randint(0, 2, (2, 1, 64, 64)).float().to(device)
        
        # Equal weights
        loss_fn = CombinedSegmentationLoss(bce_weight=0.5, dice_weight=0.5)
        loss = loss_fn(pred, target)
        
        assert loss.item() >= 0


class TestLossFactories:
    """Tests for loss factory functions."""
    
    def test_get_segmentation_loss(self, device):
        """Test segmentation loss factory."""
        loss_fn = get_segmentation_loss(loss_type="combined")
        
        pred = torch.randn(2, 1, 64, 64).to(device)
        target = torch.randint(0, 2, (2, 1, 64, 64)).float().to(device)
        
        loss = loss_fn(pred, target)
        assert loss.item() >= 0
    
    def test_get_classification_loss(self, device):
        """Test classification loss factory."""
        loss_fn = get_classification_loss(loss_type="cross_entropy")
        
        pred = torch.randn(2, 4).to(device)
        target = torch.tensor([0, 1]).to(device)
        
        loss = loss_fn(pred, target)
        assert loss.item() >= 0