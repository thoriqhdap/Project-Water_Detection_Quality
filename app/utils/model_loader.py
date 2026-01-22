#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Model Loading Utilities for Streamlit App

Utilities untuk loading dan caching model.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
import streamlit as st

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch


def get_device() -> str:
    """Get available compute device."""
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


@st.cache_resource(show_spinner=False)
def load_segmentation_model(
    checkpoint_path: str,
    architecture: str = "unet",
    encoder: str = "resnet34",
    num_classes: int = 1,
    device: str = "auto"
) -> Optional[torch.nn.Module]:
    """
    Load segmentation model with caching.
    """
    if device == "auto":
        device = get_device()
    
    try:
        from src.models.segmentation import WaterSegmentationModel
        
        # Create model
        model = WaterSegmentationModel(
            architecture=architecture,
            encoder_name=encoder,
            encoder_weights=None,
            num_classes=num_classes,
        )
        
        # Load checkpoint if exists
        checkpoint_file = Path(checkpoint_path)
        if checkpoint_file.exists():
            checkpoint = torch.load(str(checkpoint_file), map_location=device, weights_only=False)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['state_dict'])
                else:
                    model.load_state_dict(checkpoint)
            else:
                model.load_state_dict(checkpoint)
        else:
            return None
        
        model = model.to(device)
        model.eval()
        
        return model
    
    except Exception as e:
        st.error(f"Error loading segmentation model: {e}")
        import traceback
        traceback.print_exc()
        return None


@st.cache_resource(show_spinner=False)
def load_classification_model(
    checkpoint_path: str,
    backbone: str = "efficientnet_b2",
    num_classes: int = 4,
    device: str = "auto"
) -> Optional[torch.nn.Module]:
    """
    Load classification model with caching.
    """
    if device == "auto":
        device = get_device()
    
    try:
        from src.models.classification import create_classifier
        
        # Create model - pass backbone as model_name
        model = create_classifier(
            model_name=backbone,
            num_classes=num_classes,
            pretrained=False,
        )
        
        # Load checkpoint if exists
        checkpoint_file = Path(checkpoint_path)
        if checkpoint_file.exists():
            checkpoint = torch.load(str(checkpoint_file), map_location=device, weights_only=False)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['state_dict'])
                else:
                    # Try loading directly, might be just state dict
                    try:
                        model.load_state_dict(checkpoint)
                    except:
                        # If that fails, try to find any key with 'state'
                        for key in checkpoint.keys():
                            if 'state' in key.lower():
                                model.load_state_dict(checkpoint[key])
                                break
            else:
                model.load_state_dict(checkpoint)
        else:
            return None
        
        model = model.to(device)
        model.eval()
        
        return model
    
    except Exception as e:
        st.error(f"Error loading classification model: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_models(config) -> Tuple[Optional[torch.nn.Module], Optional[torch.nn.Module]]:
    """
    Load both segmentation and classification models.
    """
    device = get_device()
    
    seg_model = None
    cls_model = None
    
    # Load segmentation model
    try:
        with st.spinner("Loading segmentation model..."):
            seg_model = load_segmentation_model(
                checkpoint_path=config.model.seg_checkpoint,
                architecture=config.model.seg_architecture,
                encoder=config.model.seg_encoder,
                device=device,
            )
    except Exception as e:
        st.error(f"Error loading segmentation model: {e}")
    
    # Load classification model
    try:
        with st.spinner("Loading classification model..."):
            cls_model = load_classification_model(
                checkpoint_path=config.model.cls_checkpoint,
                backbone=config.model.cls_backbone,
                num_classes=config.model.cls_num_classes,
                device=device,
            )
    except Exception as e:
        st.error(f"Error loading classification model: {e}")
    
    return seg_model, cls_model


def get_model_info(model: Optional[torch.nn.Module]) -> Dict[str, Any]:
    """Get model information."""
    if model is None:
        return {"status": "Not loaded", "parameters": 0}
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "status": "Loaded",
        "type": model.__class__.__name__,
        "total_parameters": f"{total_params:,}",
        "trainable_parameters": f"{trainable_params:,}",
    }