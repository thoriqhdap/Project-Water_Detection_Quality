#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Loss Functions for Segmentation and Classification
"""

from typing import Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# SEGMENTATION LOSSES
# ============================================================================

class DiceLoss(nn.Module):
    """
    Dice Loss untuk segmentation.
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Loss = 1 - Dice
    """
    
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, 1, H, W) - raw logits
            target: Ground truth (B, 1, H, W) - binary
        """
        pred = torch.sigmoid(pred)
        
        # Flatten
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """
    Combined BCE + Dice Loss.
    
    Loss = bce_weight * BCE + dice_weight * Dice
    """
    
    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        smooth: float = 1e-6
    ):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(smooth=smooth)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        bce_loss = self.bce(pred, target)
        dice_loss = self.dice(pred, target)
        
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


class FocalLoss(nn.Module):
    """
    Focal Loss untuk handling class imbalance.
    
    FL = -alpha * (1-p)^gamma * log(p)
    """
    
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean"
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, C, H, W) or (B, C) - raw logits
            target: Ground truth - same shape as pred or class indices
        """
        if pred.dim() == 4:
            # Segmentation: (B, 1, H, W)
            bce_loss = F.binary_cross_entropy_with_logits(
                pred, target, reduction='none'
            )
            pt = torch.exp(-bce_loss)
            focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        else:
            # Classification: (B, C)
            ce_loss = F.cross_entropy(pred, target, reduction='none')
            pt = torch.exp(-ce_loss)
            focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class TverskyLoss(nn.Module):
    """
    Tversky Loss - generalization of Dice Loss.
    
    Allows control over false positives (alpha) and false negatives (beta).
    alpha = beta = 0.5 -> Dice Loss
    """
    
    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1e-6
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        true_pos = (pred_flat * target_flat).sum()
        false_neg = ((1 - pred_flat) * target_flat).sum()
        false_pos = (pred_flat * (1 - target_flat)).sum()
        
        tversky = (true_pos + self.smooth) / (
            true_pos + self.alpha * false_pos + self.beta * false_neg + self.smooth
        )
        
        return 1.0 - tversky


class IoULoss(nn.Module):
    """IoU Loss (Jaccard Loss)."""
    
    def __init__(self, smooth: float = 1e-6):
        super().__init__()
        self.smooth = smooth
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        pred = torch.sigmoid(pred)
        
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - iou


# ============================================================================
# CLASSIFICATION LOSSES
# ============================================================================

class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross Entropy with Label Smoothing.
    
    Reduces overconfidence and improves generalization.
    """
    
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: Predictions (B, C) - raw logits
            target: Ground truth (B,) - class indices
        """
        n_classes = pred.size(1)
        
        # Create smoothed labels
        with torch.no_grad():
            smooth_target = torch.zeros_like(pred)
            smooth_target.fill_(self.smoothing / (n_classes - 1))
            smooth_target.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        
        log_probs = F.log_softmax(pred, dim=1)
        loss = (-smooth_target * log_probs).sum(dim=1).mean()
        
        return loss


class FocalCrossEntropy(nn.Module):
    """Focal Loss untuk multi-class classification."""
    
    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean"
    ):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            pred, target,
            weight=self.weight,
            reduction='none'
        )
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# ============================================================================
# FACTORY FUNCTIONS
# ============================================================================

def get_segmentation_loss(
    loss_name: str = "bce_dice",
    **kwargs
) -> nn.Module:
    """
    Get segmentation loss function.
    
    Args:
        loss_name: 'bce', 'dice', 'bce_dice', 'focal', 'tversky', 'iou'
        **kwargs: Loss-specific parameters
    
    Returns:
        Loss function
    """
    loss_name = loss_name.lower().replace("-", "_")
    
    if loss_name == "bce":
        return nn.BCEWithLogitsLoss()
    
    elif loss_name == "dice":
        return DiceLoss(smooth=kwargs.get("smooth", 1e-6))
    
    elif loss_name in ["bce_dice", "combined"]:
        return BCEDiceLoss(
            bce_weight=kwargs.get("bce_weight", 0.5),
            dice_weight=kwargs.get("dice_weight", 0.5),
            smooth=kwargs.get("smooth", 1e-6)
        )
    
    elif loss_name == "focal":
        return FocalLoss(
            alpha=kwargs.get("alpha", 0.25),
            gamma=kwargs.get("gamma", 2.0)
        )
    
    elif loss_name == "tversky":
        return TverskyLoss(
            alpha=kwargs.get("alpha", 0.5),
            beta=kwargs.get("beta", 0.5)
        )
    
    elif loss_name == "iou":
        return IoULoss(smooth=kwargs.get("smooth", 1e-6))
    
    else:
        raise ValueError(f"Unknown segmentation loss: {loss_name}")


def get_classification_loss(
    loss_name: str = "cross_entropy",
    **kwargs
) -> nn.Module:
    """
    Get classification loss function.
    
    Args:
        loss_name: 'cross_entropy', 'label_smoothing', 'focal'
        **kwargs: Loss-specific parameters
    
    Returns:
        Loss function
    """
    loss_name = loss_name.lower().replace("-", "_")
    
    if loss_name in ["cross_entropy", "ce"]:
        weight = kwargs.get("weight", None)
        label_smoothing = kwargs.get("label_smoothing", 0.0)
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
    
    elif loss_name == "label_smoothing":
        return LabelSmoothingCrossEntropy(
            smoothing=kwargs.get("smoothing", 0.1)
        )
    
    elif loss_name == "focal":
        return FocalCrossEntropy(
            gamma=kwargs.get("gamma", 2.0),
            weight=kwargs.get("weight", None)
        )
    
    else:
        raise ValueError(f"Unknown classification loss: {loss_name}")


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Testing Loss Functions...")
    print("=" * 60)
    
    # Test segmentation losses
    print("\n1. Segmentation Losses:")
    
    pred_seg = torch.randn(2, 1, 64, 64)
    target_seg = torch.randint(0, 2, (2, 1, 64, 64)).float()
    
    losses_seg = [
        ("BCE", nn.BCEWithLogitsLoss()),
        ("Dice", DiceLoss()),
        ("BCE+Dice", BCEDiceLoss()),
        ("Focal", FocalLoss()),
        ("Tversky", TverskyLoss()),
        ("IoU", IoULoss()),
    ]
    
    for name, loss_fn in losses_seg:
        loss = loss_fn(pred_seg, target_seg)
        print(f"   {name}: {loss.item():.4f}")
    
    # Test classification losses
    print("\n2. Classification Losses:")
    
    pred_cls = torch.randn(8, 4)  # 8 samples, 4 classes
    target_cls = torch.randint(0, 4, (8,))
    
    losses_cls = [
        ("CrossEntropy", nn.CrossEntropyLoss()),
        ("LabelSmoothing", LabelSmoothingCrossEntropy(0.1)),
        ("Focal", FocalCrossEntropy(gamma=2.0)),
    ]
    
    for name, loss_fn in losses_cls:
        loss = loss_fn(pred_cls, target_cls)
        print(f"   {name}: {loss.item():.4f}")
    
    # Test factory functions
    print("\n3. Factory Functions:")
    
    seg_loss = get_segmentation_loss("bce_dice", bce_weight=0.3, dice_weight=0.7)
    print(f"   get_segmentation_loss('bce_dice'): {type(seg_loss).__name__}")
    
    cls_loss = get_classification_loss("focal", gamma=2.0)
    print(f"   get_classification_loss('focal'): {type(cls_loss).__name__}")
    
    print("\n" + "=" * 60)
    print("✓ All loss function tests passed!")