#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for Inference Pipeline
"""

import pytest
import torch
import numpy as np

from src.inference.pipeline import WaterQualityPipeline


class TestWaterQualityPipeline:
    """Tests for inference pipeline."""
    
    @pytest.fixture
    def pipeline(self, segmentation_model, classification_model, device):
        """Create pipeline for testing."""
        return WaterQualityPipeline(
            segmentation_checkpoint=None,
            classification_checkpoint=None,
            device=device,
            seg_model=segmentation_model,
            cls_model=classification_model,
        )
    
    def test_pipeline_creation(self, pipeline):
        """Test pipeline creation."""
        assert pipeline is not None
    
    def test_analyze_image(self, pipeline, sample_image):
        """Test image analysis."""
        result = pipeline.analyze(sample_image)
        
        assert 'has_water' in result
        assert 'water_ratio' in result
        assert 'mask' in result
    
    def test_result_structure(self, pipeline, sample_image):
        """Test result has correct structure."""
        result = pipeline.analyze(sample_image)
        
        assert isinstance(result['has_water'], bool)
        assert isinstance(result['water_ratio'], float)
        assert isinstance(result['mask'], np.ndarray)
        
        if result['has_water']:
            assert result['classification'] is not None
            assert 'class_name' in result['classification']
            assert 'confidence' in result['classification']
    
    def test_water_ratio_range(self, pipeline, sample_image):
        """Test water ratio is in valid range."""
        result = pipeline.analyze(sample_image)
        
        assert 0 <= result['water_ratio'] <= 1
    
    def test_confidence_range(self, pipeline, sample_image):
        """Test confidence is in valid range if classification exists."""
        result = pipeline.analyze(sample_image)
        
        if result['classification']:
            assert 0 <= result['classification']['confidence'] <= 1
    
    def test_mask_shape(self, pipeline, sample_image):
        """Test mask has correct shape."""
        result = pipeline.analyze(sample_image)
        
        assert result['mask'].shape[:2] == sample_image.shape[:2]
    
    def test_visualization_generation(self, pipeline, sample_image):
        """Test visualization generation."""
        result = pipeline.analyze(sample_image, generate_visualization=True)
        
        if result.get('visualization'):
            assert 'mask_overlay' in result['visualization']
            assert 'masked_image' in result['visualization']