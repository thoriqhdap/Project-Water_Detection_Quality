#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for Data Transforms
"""

import pytest
import numpy as np
import torch

from src.data.transforms import (
    get_segmentation_transforms,
    get_classification_transforms,
)


class TestSegmentationTransforms:
    """Tests for segmentation transforms."""
    
    def test_train_transforms(self, sample_image, sample_mask):
        """Test training transforms."""
        transform = get_segmentation_transforms(split="train", image_size=256)
        
        result = transform(image=sample_image, mask=sample_mask)
        
        assert 'image' in result
        assert 'mask' in result
        assert isinstance(result['image'], torch.Tensor)
        assert isinstance(result['mask'], torch.Tensor)
    
    def test_val_transforms(self, sample_image, sample_mask):
        """Test validation transforms."""
        transform = get_segmentation_transforms(split="val", image_size=256)
        
        result = transform(image=sample_image, mask=sample_mask)
        
        assert result['image'].shape == (3, 256, 256)
        assert result['mask'].shape == (1, 256, 256)
    
    def test_output_shape(self, sample_image, sample_mask):
        """Test output tensor shapes."""
        transform = get_segmentation_transforms(split="train", image_size=512)
        
        result = transform(image=sample_image, mask=sample_mask)
        
        assert result['image'].shape == (3, 512, 512)
        assert result['mask'].shape == (1, 512, 512)
    
    def test_image_normalization(self, sample_image, sample_mask):
        """Test image is normalized."""
        transform = get_segmentation_transforms(split="val", image_size=256)
        
        result = transform(image=sample_image, mask=sample_mask)
        
        # After normalization, values should be roughly in [-3, 3] range
        # (depending on ImageNet mean/std)
        assert result['image'].min() >= -5
        assert result['image'].max() <= 5
    
    def test_mask_binary(self, sample_image, sample_mask):
        """Test mask remains binary-like."""
        transform = get_segmentation_transforms(split="val", image_size=256)
        
        result = transform(image=sample_image, mask=sample_mask)
        
        # Mask should be in [0, 1]
        assert result['mask'].min() >= 0
        assert result['mask'].max() <= 1


class TestClassificationTransforms:
    """Tests for classification transforms."""
    
    def test_train_transforms(self, sample_image):
        """Test training transforms."""
        transform = get_classification_transforms(split="train", image_size=224)
        
        result = transform(image=sample_image)
        
        assert 'image' in result
        assert isinstance(result['image'], torch.Tensor)
    
    def test_val_transforms(self, sample_image):
        """Test validation transforms."""
        transform = get_classification_transforms(split="val", image_size=224)
        
        result = transform(image=sample_image)
        
        assert result['image'].shape == (3, 224, 224)
    
    def test_different_sizes(self, sample_image):
        """Test different input sizes."""
        for size in [224, 260, 300]:
            transform = get_classification_transforms(split="val", image_size=size)
            result = transform(image=sample_image)
            
            assert result['image'].shape == (3, size, size)