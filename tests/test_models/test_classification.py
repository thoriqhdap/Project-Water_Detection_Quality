#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Tests for Classification Models
"""

import pytest
import torch

from src.models.classification import create_classifier


class TestClassificationModel:
    """Tests for classification model."""
    
    def test_model_creation(self, device):
        """Test model creation."""
        model = create_classifier(
            model_name="efficientnet_b0",
            num_classes=4,
            pretrained=False,
        )
        model = model.to(device)
        
        assert model is not None
        assert isinstance(model, torch.nn.Module)
    
    def test_different_backbones(self, device):
        """Test different backbone architectures."""
        backbones = ["efficientnet_b0", "resnet18", "mobilenet_v2"]
        
        for backbone in backbones:
            model = create_classifier(
                model_name=backbone,
                num_classes=4,
                pretrained=False,
            )
            model = model.to(device)
            
            assert model is not None
    
    def test_forward_pass(self, classification_model, device):
        """Test forward pass."""
        batch_size = 2
        x = torch.randn(batch_size, 3, 224, 224).to(device)
        
        classification_model.eval()
        with torch.no_grad():
            output = classification_model(x)
        
        assert output.shape == (batch_size, 4)  # 4 classes
    
    def test_output_logits(self, classification_model, device):
        """Test output is logits (not probabilities)."""
        x = torch.randn(1, 3, 224, 224).to(device)
        
        classification_model.eval()
        with torch.no_grad():
            output = classification_model(x)
        
        # Logits can be any real number
        assert output.dtype == torch.float32
    
    def test_softmax_probabilities(self, classification_model, device):
        """Test softmax gives valid probabilities."""
        x = torch.randn(1, 3, 224, 224).to(device)
        
        classification_model.eval()
        with torch.no_grad():
            logits = classification_model(x)
            probs = torch.softmax(logits, dim=1)
        
        # Probabilities should sum to 1
        assert torch.allclose(probs.sum(dim=1), torch.ones(1).to(device), atol=1e-5)
        
        # All probabilities should be in [0, 1]
        assert probs.min() >= 0
        assert probs.max() <= 1
    
    def test_training_mode(self, classification_model, device):
        """Test model in training mode."""
        x = torch.randn(2, 3, 224, 224).to(device)
        y = torch.tensor([0, 1]).to(device)
        
        classification_model.train()
        output = classification_model(x)
        
        loss_fn = torch.nn.CrossEntropyLoss()
        loss = loss_fn(output, y)
        
        loss.backward()
        
        assert loss.item() >= 0
    
    def test_different_num_classes(self, device):
        """Test model with different number of classes."""
        for num_classes in [2, 4, 10]:
            model = create_classifier(
                model_name="efficientnet_b0",
                num_classes=num_classes,
                pretrained=False,
            )
            model = model.to(device)
            
            x = torch.randn(1, 3, 224, 224).to(device)
            
            model.eval()
            with torch.no_grad():
                output = model(x)
            
            assert output.shape == (1, num_classes)