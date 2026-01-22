#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Segmentation Inference
"""

from typing import Dict, Optional, Union, Tuple
from pathlib import Path
import numpy as np
import cv2
import torch
from torch.cuda.amp import autocast

from .base_predictor import BasePredictor
from ..models.segmentation import WaterSegmentationModel, create_segmentation_model


class SegmentationPredictor(BasePredictor):
    """
    Predictor untuk water segmentation.
    """
    
    def __init__(
        self,
        model: torch.nn.Module = None,
        checkpoint_path: str = None,
        device: str = "auto",
        use_amp: bool = True,
        input_size: int = 512,
        threshold: float = 0.5,
        # Model config (if creating new model)
        architecture: str = "unet",
        encoder_name: str = "resnet34"
    ):
        """
        Initialize segmentation predictor.
        
        Args:
            model: Pre-created model
            checkpoint_path: Path to checkpoint
            device: Device to use
            use_amp: Use mixed precision
            input_size: Input image size
            threshold: Segmentation threshold
            architecture: Model architecture (if creating new)
            encoder_name: Encoder backbone (if creating new)
        """
        # Create model if not provided
        if model is None and checkpoint_path:
            model = WaterSegmentationModel(
                architecture=architecture,
                encoder_name=encoder_name,
                encoder_weights=None  # Will load from checkpoint
            )
        
        super().__init__(model, checkpoint_path, device, use_amp)
        
        self.input_size = input_size
        self.threshold = threshold
    
    @torch.no_grad()
    def predict(
        self,
        image: Union[np.ndarray, str, Path],
        return_prob: bool = False,
        resize_to_original: bool = True
    ) -> Dict:
        """
        Predict segmentation mask.
        
        Args:
            image: Input image (BGR/RGB numpy array or path)
            return_prob: Return probability map
            resize_to_original: Resize mask to original image size
        
        Returns:
            Dict with 'mask', optionally 'prob', 'water_ratio'
        """
        # Preprocess
        tensor = self.preprocess_image(image, self.input_size)
        
        # Inference
        with autocast(enabled=self.use_amp):
            output = self.model(tensor)
        
        # Postprocess
        prob = torch.sigmoid(output)
        mask = (prob > self.threshold).float()
        
        # To numpy
        prob_np = prob.squeeze().cpu().numpy()
        mask_np = mask.squeeze().cpu().numpy().astype(np.uint8)
        
        # Resize to original
        if resize_to_original and hasattr(self, 'original_size'):
            h, w = self.original_size
            mask_np = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
            prob_np = cv2.resize(prob_np, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Calculate water ratio
        water_ratio = mask_np.sum() / mask_np.size
        
        result = {
            'mask': mask_np,
            'water_ratio': water_ratio,
        }
        
        if return_prob:
            result['prob'] = prob_np
        
        return result
    
    @torch.no_grad()
    def predict_with_tta(
        self,
        image: Union[np.ndarray, str, Path],
        resize_to_original: bool = True
    ) -> Dict:
        """
        Predict with test-time augmentation.
        
        Averages predictions from original + flipped versions.
        """
        # Preprocess
        tensor = self.preprocess_image(image, self.input_size)
        
        # Original
        with autocast(enabled=self.use_amp):
            out1 = torch.sigmoid(self.model(tensor))
        
        # Horizontal flip
        tensor_hflip = torch.flip(tensor, dims=[3])
        with autocast(enabled=self.use_amp):
            out2 = torch.flip(torch.sigmoid(self.model(tensor_hflip)), dims=[3])
        
        # Vertical flip
        tensor_vflip = torch.flip(tensor, dims=[2])
        with autocast(enabled=self.use_amp):
            out3 = torch.flip(torch.sigmoid(self.model(tensor_vflip)), dims=[2])
        
        # Average
        prob = (out1 + out2 + out3) / 3.0
        mask = (prob > self.threshold).float()
        
        # To numpy
        prob_np = prob.squeeze().cpu().numpy()
        mask_np = mask.squeeze().cpu().numpy().astype(np.uint8)
        
        # Resize
        if resize_to_original and hasattr(self, 'original_size'):
            h, w = self.original_size
            mask_np = cv2.resize(mask_np, (w, h), interpolation=cv2.INTER_NEAREST)
            prob_np = cv2.resize(prob_np, (w, h), interpolation=cv2.INTER_LINEAR)
        
        water_ratio = mask_np.sum() / mask_np.size
        
        return {
            'mask': mask_np,
            'prob': prob_np,
            'water_ratio': water_ratio,
        }
    
    def apply_mask_to_image(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (0, 119, 190)
    ) -> np.ndarray:
        """
        Apply colored mask overlay to image.
        
        Args:
            image: Original image (H, W, 3)
            mask: Binary mask (H, W)
            alpha: Overlay transparency
            color: Mask color (R, G, B)
        
        Returns:
            Image with mask overlay
        """
        # Ensure same size
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        
        # Create colored mask
        colored_mask = np.zeros_like(image)
        colored_mask[mask > 0] = color
        
        # Blend
        overlay = image.copy()
        overlay = cv2.addWeighted(overlay, 1 - alpha, colored_mask, alpha, 0)
        
        # Only apply where mask is positive
        result = image.copy()
        result[mask > 0] = overlay[mask > 0]
        
        return result
    
    def extract_water_region(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        background: Tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        """
        Extract only water region from image.
        
        Args:
            image: Original image
            mask: Binary mask
            background: Background color for non-water
        
        Returns:
            Image with only water region
        """
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]),
                            interpolation=cv2.INTER_NEAREST)
        
        result = np.full_like(image, background)
        result[mask > 0] = image[mask > 0]
        
        return result


# Testing
if __name__ == "__main__":
    print("Testing SegmentationPredictor...")
    
    # Create dummy model
    model = WaterSegmentationModel(
        architecture="unet",
        encoder_name="resnet34",
        encoder_weights="imagenet"
    )
    
    predictor = SegmentationPredictor(
        model=model,
        input_size=512,
        threshold=0.5
    )
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Predict
    result = predictor.predict(dummy_image, return_prob=True)
    
    print(f"Mask shape: {result['mask'].shape}")
    print(f"Prob shape: {result['prob'].shape}")
    print(f"Water ratio: {result['water_ratio']:.2%}")
    
    # Test TTA
    result_tta = predictor.predict_with_tta(dummy_image)
    print(f"TTA mask shape: {result_tta['mask'].shape}")
    
    print("\n✓ SegmentationPredictor test passed!")