#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for Metrics
"""

import pytest
import torch
import numpy as np

from src.training.metrics import SegmentationMetrics, ClassificationMetrics


class TestSegmentationMetrics:
    """Tests for segmentation metrics."""
    
    def test_perfect_iou(self, device):
        """Test IoU is 1 for perfect prediction."""
        metrics = SegmentationMetrics()
        
        pred = torch.ones(1, 1, 64, 64).to(device)
        target = torch.ones(1, 1, 64, 64).to(device)
        
        metrics.update(pred, target)
        results = metrics.compute()
        
        assert results['iou'] > 0.99
    
    def test_zero_iou(self, device):
        """Test IoU is 0 for completely wrong prediction."""
        metrics = SegmentationMetrics()
        
        pred = torch.ones(1, 1, 64, 64).to(device)
        target = torch.zeros(1, 1, 64, 64).to(device)
        
        metrics.update(pred, target)
        results = metrics.compute()
        
        assert results['iou'] < 0.01
    
    def test_metrics_reset(self, device):
        """Test metrics reset."""
        metrics = SegmentationMetrics()
        
        pred = torch.rand(1, 1, 64, 64).to(device)
        target = torch.randint(0, 2, (1, 1, 64, 64)).float().to(device)
        
        metrics.update(pred, target)
        metrics.reset()
        
        results = metrics.compute()
        
        # After reset, should have default values
        assert 'iou' in results


class TestClassificationMetrics:
    """Tests for classification metrics."""
    
    def test_perfect_accuracy(self, device):
        """Test accuracy is 1 for perfect prediction."""
        metrics = ClassificationMetrics(num_classes=4)
        
        pred = torch.tensor([[10, 0, 0, 0], [0, 10, 0, 0]]).float().to(device)
        target = torch.tensor([0, 1]).to(device)
        
        metrics.update(pred, target)
        results = metrics.compute()
        
        assert results['accuracy'] == 1.0
    
    def test_zero_accuracy(self, device):
        """Test accuracy is 0 for completely wrong prediction."""
        metrics = ClassificationMetrics(num_classes=4)
        
        pred = torch.tensor([[0, 10, 0, 0], [10, 0, 0, 0]]).float().to(device)
        target = torch.tensor([0, 1]).to(device)
        
        metrics.update(pred, target)
        results = metrics.compute()
        
        assert results['accuracy'] == 0.0
    
    def test_batch_accumulation(self, device):
        """Test metrics accumulate across batches."""
        metrics = ClassificationMetrics(num_classes=4)
        
        # First batch - all correct
        pred1 = torch.tensor([[10, 0, 0, 0], [0, 10, 0, 0]]).float().to(device)
        target1 = torch.tensor([0, 1]).to(device)
        metrics.update(pred1, target1)
        
        # Second batch - all wrong
        pred2 = torch.tensor([[0, 10, 0, 0], [10, 0, 0, 0]]).float().to(device)
        target2 = torch.tensor([0, 1]).to(device)
        metrics.update(pred2, target2)
        
        results = metrics.compute()
        
        # Overall accuracy should be 50%
        assert results['accuracy'] == 0.5