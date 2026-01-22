#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for Segmentation Models
"""

import pytest
import torch
import numpy as np

from src.models.segmentation import WaterSegmentationModel


class TestWaterSegmentationModel:
    """Tests for WaterSegmentationModel."""
    
    def test_model_creation_unet(self, device):
        """Test U-Net model creation."""
        model = WaterSegmentationModel(
            architecture="unet",
            encoder_name="resnet18",
            encoder_weights=None,
            num_classes=1,
        )
        model = model.to(device)
        
        assert model is not None
        assert isinstance(model, torch.nn.Module)
    
    def test_model_creation_deeplabv3plus(self, device):
        """Test DeepLabV3+ model creation."""
        model = WaterSegmentationModel(
            architecture="deeplabv3plus",
            encoder_name="resnet18",
            encoder_weights=None,
            num_classes=1,
        )
        model = model.to(device)
        
        assert model is not None
    
    def test_forward_pass(self, segmentation_model, sample_image_tensor):
        """Test forward pass."""
        segmentation_model.eval()
        
        with torch.no_grad():
            output = segmentation_model(sample_image_tensor)
        
        assert output is not None
        assert output.shape[0] == sample_image_tensor.shape[0]  # Batch size
        assert output.shape[1] == 1  # Num classes
    
    def test_output_shape(self, segmentation_model, device):
        """Test output shape matches input spatial dimensions."""
        batch_size = 2
        height, width = 256, 256
        
        x = torch.randn(batch_size, 3, height, width).to(device)
        
        segmentation_model.eval()
        with torch.no_grad():
            output = segmentation_model(x)
        
        assert output.shape == (batch_size, 1, height, width)
    
    def test_different_input_sizes(self, segmentation_model, device):
        """Test model with different input sizes."""
        segmentation_model.eval()
        
        for size in [128, 256, 512]:
            x = torch.randn(1, 3, size, size).to(device)
            
            with torch.no_grad():
                output = segmentation_model(x)
            
            assert output.shape == (1, 1, size, size)
    
    def test_training_mode(self, segmentation_model, sample_image_tensor, sample_mask_tensor):
        """Test model in training mode."""
        segmentation_model.train()
        
        output = segmentation_model(sample_image_tensor)
        
        # Compute loss
        loss_fn = torch.nn.BCEWithLogitsLoss()
        loss = loss_fn(output, sample_mask_tensor)
        
        # Backward pass
        loss.backward()
        
        assert loss.item() >= 0
    
    def test_parameter_count(self, segmentation_model):
        """Test model has reasonable parameter count."""
        total_params = sum(p.numel() for p in segmentation_model.parameters())
        trainable_params = sum(p.numel() for p in segmentation_model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params > 0
        assert trainable_params <= total_params


class TestSegmentationInference:
    """Tests for segmentation inference."""
    
    def test_sigmoid_output(self, segmentation_model, sample_image_tensor):
        """Test sigmoid output is in [0, 1]."""
        segmentation_model.eval()
        
        with torch.no_grad():
            logits = segmentation_model(sample_image_tensor)
            probs = torch.sigmoid(logits)
        
        assert probs.min() >= 0
        assert probs.max() <= 1
    
    def test_threshold_mask(self, segmentation_model, sample_image_tensor):
        """Test thresholding produces binary mask."""
        segmentation_model.eval()
        
        with torch.no_grad():
            logits = segmentation_model(sample_image_tensor)
            probs = torch.sigmoid(logits)
            mask = (probs > 0.5).float()
        
        unique_values = torch.unique(mask)
        assert len(unique_values) <= 2
        assert all(v in [0, 1] for v in unique_values.tolist())