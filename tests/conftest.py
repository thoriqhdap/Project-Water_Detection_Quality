#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Pytest Configuration and Fixtures

Shared fixtures untuk semua tests.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import torch
from PIL import Image
import tempfile
import shutil

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================================
# CONFIGURATION
# ============================================================================

def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU"
    )


# ============================================================================
# FIXTURES - BASIC
# ============================================================================

@pytest.fixture(scope="session")
def project_root():
    """Return project root directory."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def device():
    """Return available device."""
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture
def temp_dir():
    """Create temporary directory for tests."""
    temp_path = tempfile.mkdtemp()
    yield Path(temp_path)
    shutil.rmtree(temp_path)


# ============================================================================
# FIXTURES - IMAGES
# ============================================================================

@pytest.fixture
def sample_image():
    """Create sample RGB image."""
    return np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)


@pytest.fixture
def sample_image_batch():
    """Create batch of sample images."""
    return np.random.randint(0, 255, (4, 256, 256, 3), dtype=np.uint8)


@pytest.fixture
def sample_mask():
    """Create sample binary mask."""
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[64:192, 64:192] = 255  # Square in center
    return mask


@pytest.fixture
def sample_image_tensor(sample_image, device):
    """Create sample image tensor."""
    tensor = torch.from_numpy(sample_image).permute(2, 0, 1).float() / 255.0
    return tensor.unsqueeze(0).to(device)


@pytest.fixture
def sample_mask_tensor(sample_mask, device):
    """Create sample mask tensor."""
    tensor = torch.from_numpy(sample_mask).float() / 255.0
    return tensor.unsqueeze(0).unsqueeze(0).to(device)


# ============================================================================
# FIXTURES - MODELS
# ============================================================================

@pytest.fixture
def segmentation_model(device):
    """Create segmentation model for testing."""
    from src.models.segmentation import WaterSegmentationModel
    
    model = WaterSegmentationModel(
        architecture="unet",
        encoder_name="resnet18",  # Smaller for testing
        encoder_weights=None,
        num_classes=1,
    )
    return model.to(device)


@pytest.fixture
def classification_model(device):
    """Create classification model for testing."""
    from src.models.classification import create_classifier
    
    model = create_classifier(
        model_name="efficientnet_b0",  # Smaller for testing
        num_classes=4,
        pretrained=False,
    )
    return model.to(device)


# ============================================================================
# FIXTURES - DATASETS
# ============================================================================

@pytest.fixture
def sample_dataset_dir(temp_dir):
    """Create sample dataset directory structure."""
    # Create directories
    for split in ['train', 'val', 'test']:
        for subdir in ['images', 'masks']:
            (temp_dir / split / subdir).mkdir(parents=True, exist_ok=True)
    
    # Create sample images
    for split in ['train', 'val', 'test']:
        n_samples = 10 if split == 'train' else 5
        
        for i in range(n_samples):
            # Create image
            img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            img_path = temp_dir / split / 'images' / f'image_{i:03d}.png'
            Image.fromarray(img).save(img_path)
            
            # Create mask
            mask = np.random.randint(0, 2, (128, 128), dtype=np.uint8) * 255
            mask_path = temp_dir / split / 'masks' / f'image_{i:03d}.png'
            Image.fromarray(mask).save(mask_path)
    
    return temp_dir


@pytest.fixture
def sample_classification_dir(temp_dir):
    """Create sample classification dataset directory."""
    classes = ['clean', 'polluted']
    
    for cls in classes:
        cls_dir = temp_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        
        for i in range(10):
            img = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
            img_path = cls_dir / f'{cls}_{i:03d}.png'
            Image.fromarray(img).save(img_path)
    
    return temp_dir


# ============================================================================
# FIXTURES - CONFIGS
# ============================================================================

@pytest.fixture
def sample_config():
    """Create sample training config."""
    return {
        'model': {
            'name': 'unet',
            'encoder_name': 'resnet18',
            'num_classes': 1,
        },
        'data': {
            'image_size': 256,
            'batch_size': 2,
        },
        'training': {
            'epochs': 2,
            'learning_rate': 0.001,
        },
    }