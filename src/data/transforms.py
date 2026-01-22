#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Transforms & Augmentation using Albumentations
"""

from typing import List, Optional, Tuple
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import torch


# ImageNet normalization values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================================
# SEGMENTATION TRANSFORMS
# ============================================================================

def get_segmentation_transforms(
    split: str = "train",
    image_size: int = 512,
    mean: List[float] = None,
    std: List[float] = None
) -> A.Compose:
    """
    Get transforms for segmentation task.
    
    Args:
        split: 'train', 'val', or 'test'
        image_size: Target image size
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Albumentations Compose object
    """
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD
    
    if split == "train":
        return A.Compose([
            A.Resize(image_size, image_size),
            
            # Geometric transforms
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=30,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.5
            ),
            
            # Color transforms
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=1.0
                ),
                A.CLAHE(clip_limit=2.0, p=1.0),
            ], p=0.5),
            
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=10,
                p=0.3
            ),
            
            # Noise & blur
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.MotionBlur(blur_limit=5, p=1.0),
            ], p=0.2),
            
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            
            # Normalize and convert
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    
    else:  # val or test
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])


# ============================================================================
# CLASSIFICATION TRANSFORMS
# ============================================================================

def get_classification_transforms(
    split: str = "train",
    image_size: int = 260,
    mean: List[float] = None,
    std: List[float] = None
) -> A.Compose:
    """
    Get transforms for classification task.
    
    Args:
        split: 'train', 'val', or 'test'
        image_size: Target image size (260 for EfficientNet-B2)
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Albumentations Compose object
    """
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD
    
    if split == "train":
        return A.Compose([
            A.Resize(image_size, image_size),
            
            # Geometric transforms
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.15,
                rotate_limit=20,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.4
            ),
            
            # Color transforms (important for water quality)
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.3,
                    contrast_limit=0.3,
                    p=1.0
                ),
                A.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.3,
                    hue=0.1,
                    p=1.0
                ),
            ], p=0.6),
            
            A.HueSaturationValue(
                hue_shift_limit=15,
                sat_shift_limit=30,
                val_shift_limit=15,
                p=0.4
            ),
            
            A.RGBShift(
                r_shift_limit=20,
                g_shift_limit=20,
                b_shift_limit=20,
                p=0.3
            ),
            
            # Quality degradation
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.GaussNoise(var_limit=(10.0, 30.0), p=1.0),
            ], p=0.3),
            
            # Cutout (regularization)
            A.CoarseDropout(
                max_holes=8,
                max_height=int(image_size * 0.125),
                max_width=int(image_size * 0.125),
                min_holes=1,
                min_height=int(image_size * 0.03),
                min_width=int(image_size * 0.03),
                fill_value=0,
                p=0.3
            ),
            
            # Normalize and convert
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    
    else:  # val or test
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])


# ============================================================================
# INFERENCE TRANSFORMS
# ============================================================================

def get_inference_transforms(
    task: str = "segmentation",
    image_size: int = None,
    mean: List[float] = None,
    std: List[float] = None
) -> A.Compose:
    """
    Get transforms for inference.
    
    Args:
        task: 'segmentation' or 'classification'
        image_size: Target size (default: 512 for seg, 260 for cls)
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Albumentations Compose object
    """
    if image_size is None:
        image_size = 512 if task == "segmentation" else 260
    
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD
    
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])


# ============================================================================
# TTA (Test Time Augmentation)
# ============================================================================

def get_tta_transforms(
    image_size: int = 512,
    mean: List[float] = None,
    std: List[float] = None
) -> List[A.Compose]:
    """
    Get list of transforms for test-time augmentation.
    
    Returns list of transforms for:
    - Original
    - Horizontal flip
    - Vertical flip
    """
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD
    
    base = [
        A.Resize(image_size, image_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ]
    
    return [
        A.Compose(base),
        A.Compose([A.HorizontalFlip(p=1.0)] + base),
        A.Compose([A.VerticalFlip(p=1.0)] + base),
    ]


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def denormalize(
    tensor: torch.Tensor,
    mean: List[float] = None,
    std: List[float] = None
) -> np.ndarray:
    """
    Denormalize tensor back to [0, 255] range for visualization.
    
    Args:
        tensor: Normalized tensor (C, H, W) or (B, C, H, W)
        mean: Normalization mean
        std: Normalization std
    
    Returns:
        Numpy array in uint8 [0, 255]
    """
    mean = mean or IMAGENET_MEAN
    std = std or IMAGENET_STD
    
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.cpu().numpy()
    
    # Handle batch dimension
    if tensor.ndim == 4:
        return np.stack([denormalize(t, mean, std) for t in tensor])
    
    # (C, H, W) -> (H, W, C)
    if tensor.shape[0] in [1, 3]:
        tensor = tensor.transpose(1, 2, 0)
    
    # Denormalize
    mean = np.array(mean)
    std = np.array(std)
    tensor = tensor * std + mean
    
    # Clip and convert
    tensor = np.clip(tensor * 255, 0, 255).astype(np.uint8)
    
    return tensor


def tensor_to_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert tensor to displayable image."""
    return denormalize(tensor)


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Testing transforms...")
    
    # Create dummy image and mask
    dummy_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    dummy_mask = np.random.randint(0, 2, (256, 256), dtype=np.uint8)
    
    # Test segmentation transforms
    print("\n1. Segmentation transforms:")
    seg_train = get_segmentation_transforms("train", 512)
    seg_val = get_segmentation_transforms("val", 512)
    
    result = seg_train(image=dummy_image, mask=dummy_mask)
    print(f"   Train - Image: {result['image'].shape}, Mask: {result['mask'].shape}")
    
    result = seg_val(image=dummy_image, mask=dummy_mask)
    print(f"   Val - Image: {result['image'].shape}, Mask: {result['mask'].shape}")
    
    # Test classification transforms
    print("\n2. Classification transforms:")
    cls_train = get_classification_transforms("train", 260)
    cls_val = get_classification_transforms("val", 260)
    
    result = cls_train(image=dummy_image)
    print(f"   Train - Image: {result['image'].shape}")
    
    result = cls_val(image=dummy_image)
    print(f"   Val - Image: {result['image'].shape}")
    
    # Test inference transforms
    print("\n3. Inference transforms:")
    inf_seg = get_inference_transforms("segmentation")
    inf_cls = get_inference_transforms("classification")
    
    result = inf_seg(image=dummy_image)
    print(f"   Segmentation: {result['image'].shape}")
    
    result = inf_cls(image=dummy_image)
    print(f"   Classification: {result['image'].shape}")
    
    # Test denormalize
    print("\n4. Denormalize:")
    tensor = result['image']
    img = denormalize(tensor)
    print(f"   Tensor {tensor.shape} -> Image {img.shape}, dtype={img.dtype}")
    
    print("\n✓ All transform tests passed!")