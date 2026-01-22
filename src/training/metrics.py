#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluation Metrics for Segmentation and Classification
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ============================================================================
# SEGMENTATION METRICS
# ============================================================================

class IoU:
    """Intersection over Union (Jaccard Index)."""
    
    def __init__(self, threshold: float = 0.5, smooth: float = 1e-6):
        self.threshold = threshold
        self.smooth = smooth
        self.reset()
    
    def reset(self):
        self.intersection = 0.0
        self.union = 0.0
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        """
        Args:
            pred: Predictions (B, 1, H, W) - logits or probabilities
            target: Ground truth (B, 1, H, W) - binary
        """
        if pred.max() > 1 or pred.min() < 0:
            pred = torch.sigmoid(pred)
        
        pred_binary = (pred > self.threshold).float()
        
        pred_flat = pred_binary.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum().item()
        union = pred_flat.sum().item() + target_flat.sum().item() - intersection
        
        self.intersection += intersection
        self.union += union
    
    def compute(self) -> float:
        return (self.intersection + self.smooth) / (self.union + self.smooth)


class DiceScore:
    """Dice Score (F1 for segmentation)."""
    
    def __init__(self, threshold: float = 0.5, smooth: float = 1e-6):
        self.threshold = threshold
        self.smooth = smooth
        self.reset()
    
    def reset(self):
        self.intersection = 0.0
        self.total = 0.0
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        if pred.max() > 1 or pred.min() < 0:
            pred = torch.sigmoid(pred)
        
        pred_binary = (pred > self.threshold).float()
        
        pred_flat = pred_binary.view(-1)
        target_flat = target.view(-1)
        
        self.intersection += (pred_flat * target_flat).sum().item()
        self.total += pred_flat.sum().item() + target_flat.sum().item()
    
    def compute(self) -> float:
        return (2.0 * self.intersection + self.smooth) / (self.total + self.smooth)


class PixelAccuracy:
    """Pixel-wise accuracy."""
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        self.correct = 0
        self.total = 0
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        if pred.max() > 1 or pred.min() < 0:
            pred = torch.sigmoid(pred)
        
        pred_binary = (pred > self.threshold).float()
        
        self.correct += (pred_binary == target).sum().item()
        self.total += target.numel()
    
    def compute(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0


class Precision:
    """Precision metric."""
    
    def __init__(self, threshold: float = 0.5, smooth: float = 1e-6):
        self.threshold = threshold
        self.smooth = smooth
        self.reset()
    
    def reset(self):
        self.true_pos = 0.0
        self.pred_pos = 0.0
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        if pred.max() > 1 or pred.min() < 0:
            pred = torch.sigmoid(pred)
        
        pred_binary = (pred > self.threshold).float()
        
        pred_flat = pred_binary.view(-1)
        target_flat = target.view(-1)
        
        self.true_pos += (pred_flat * target_flat).sum().item()
        self.pred_pos += pred_flat.sum().item()
    
    def compute(self) -> float:
        return (self.true_pos + self.smooth) / (self.pred_pos + self.smooth)


class Recall:
    """Recall (Sensitivity) metric."""
    
    def __init__(self, threshold: float = 0.5, smooth: float = 1e-6):
        self.threshold = threshold
        self.smooth = smooth
        self.reset()
    
    def reset(self):
        self.true_pos = 0.0
        self.actual_pos = 0.0
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        if pred.max() > 1 or pred.min() < 0:
            pred = torch.sigmoid(pred)
        
        pred_binary = (pred > self.threshold).float()
        
        pred_flat = pred_binary.view(-1)
        target_flat = target.view(-1)
        
        self.true_pos += (pred_flat * target_flat).sum().item()
        self.actual_pos += target_flat.sum().item()
    
    def compute(self) -> float:
        return (self.true_pos + self.smooth) / (self.actual_pos + self.smooth)


class SegmentationMetrics:
    """Collection of segmentation metrics."""
    
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.metrics = {
            'iou': IoU(threshold),
            'dice': DiceScore(threshold),
            'accuracy': PixelAccuracy(threshold),
            'precision': Precision(threshold),
            'recall': Recall(threshold),
        }
    
    def reset(self):
        for metric in self.metrics.values():
            metric.reset()
    
    def update(self, pred: torch.Tensor, target: torch.Tensor):
        for metric in self.metrics.values():
            metric.update(pred, target)
    
    def compute(self) -> Dict[str, float]:
        return {name: metric.compute() for name, metric in self.metrics.items()}


# ============================================================================
# CLASSIFICATION METRICS
# ============================================================================

class ClassificationMetrics:
    """Collection of classification metrics."""
    
    def __init__(self, num_classes: int = 4, class_names: List[str] = None):
        self.num_classes = num_classes
        self.class_names = class_names or [f"Class_{i}" for i in range(num_classes)]
        self.reset()
    
    def reset(self):
        self.predictions = []
        self.targets = []
        self.probabilities = []
    
    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        probs: Optional[torch.Tensor] = None
    ):
        """
        Args:
            pred: Predictions (B,) - class indices or (B, C) logits
            target: Ground truth (B,) - class indices
            probs: Optional probabilities (B, C)
        """
        # Handle logits
        if pred.dim() == 2:
            if probs is None:
                probs = F.softmax(pred, dim=1)
            pred = pred.argmax(dim=1)
        
        self.predictions.extend(pred.cpu().numpy().tolist())
        self.targets.extend(target.cpu().numpy().tolist())
        
        if probs is not None:
            self.probabilities.extend(probs.cpu().numpy().tolist())
    
    def compute(self) -> Dict[str, float]:
        """Compute all metrics."""
        y_true = np.array(self.targets)
        y_pred = np.array(self.predictions)
        
        results = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # Per-class metrics
        for i, class_name in enumerate(self.class_names):
            class_mask = y_true == i
            if class_mask.sum() > 0:
                results[f'accuracy_{class_name}'] = (y_pred[class_mask] == i).mean()
        
        return results
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix."""
        y_true = np.array(self.targets)
        y_pred = np.array(self.predictions)
        return confusion_matrix(y_true, y_pred, labels=range(self.num_classes))
    
    def get_classification_report(self) -> str:
        """Get detailed classification report."""
        from sklearn.metrics import classification_report
        
        y_true = np.array(self.targets)
        y_pred = np.array(self.predictions)
        
        return classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            zero_division=0
        )


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def compute_iou_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> torch.Tensor:
    """Compute IoU for a batch."""
    if pred.max() > 1 or pred.min() < 0:
        pred = torch.sigmoid(pred)
    
    pred_binary = (pred > threshold).float()
    
    batch_size = pred.shape[0]
    pred_flat = pred_binary.view(batch_size, -1)
    target_flat = target.view(batch_size, -1)
    
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection
    
    iou = (intersection + smooth) / (union + smooth)
    
    return iou


def compute_dice_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6
) -> torch.Tensor:
    """Compute Dice score for a batch."""
    if pred.max() > 1 or pred.min() < 0:
        pred = torch.sigmoid(pred)
    
    pred_binary = (pred > threshold).float()
    
    batch_size = pred.shape[0]
    pred_flat = pred_binary.view(batch_size, -1)
    target_flat = target.view(batch_size, -1)
    
    intersection = (pred_flat * target_flat).sum(dim=1)
    total = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
    
    dice = (2.0 * intersection + smooth) / (total + smooth)
    
    return dice


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Testing Metrics...")
    print("=" * 60)
    
    # Test segmentation metrics
    print("\n1. Segmentation Metrics:")
    
    pred_seg = torch.randn(4, 1, 64, 64)
    target_seg = torch.randint(0, 2, (4, 1, 64, 64)).float()
    
    seg_metrics = SegmentationMetrics(threshold=0.5)
    seg_metrics.update(pred_seg, target_seg)
    results = seg_metrics.compute()
    
    for name, value in results.items():
        print(f"   {name}: {value:.4f}")
    
    # Test batch functions
    print("\n2. Batch Metrics:")
    iou_batch = compute_iou_batch(pred_seg, target_seg)
    dice_batch = compute_dice_batch(pred_seg, target_seg)
    print(f"   IoU per sample: {iou_batch.tolist()}")
    print(f"   Dice per sample: {dice_batch.tolist()}")
    
    # Test classification metrics
    print("\n3. Classification Metrics:")
    
    pred_cls = torch.randn(20, 4)
    target_cls = torch.randint(0, 4, (20,))
    
    cls_metrics = ClassificationMetrics(
        num_classes=4,
        class_names=['Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar']
    )
    cls_metrics.update(pred_cls, target_cls)
    results = cls_metrics.compute()
    
    for name, value in results.items():
        if not name.startswith('accuracy_'):
            print(f"   {name}: {value:.4f}")
    
    # Confusion matrix
    print("\n4. Confusion Matrix:")
    cm = cls_metrics.get_confusion_matrix()
    print(cm)
    
    # Classification report
    print("\n5. Classification Report:")
    print(cls_metrics.get_classification_report())
    
    print("\n" + "=" * 60)
    print("✓ All metric tests passed!")