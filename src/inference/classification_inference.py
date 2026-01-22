#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Classification Inference
"""

from typing import Dict, List, Optional, Union
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast

from .base_predictor import BasePredictor
from ..models.classification import WaterQualityClassifier, create_classifier


class ClassificationPredictor(BasePredictor):
    """
    Predictor untuk water quality classification.
    """
    
    CLASS_NAMES = ['Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar']
    CLASS_NAMES_DISPLAY = ['Bersih', 'Sedikit Kotor', 'Kotor', 'Sangat Tercemar']
    
    # Colors for each class (RGB)
    CLASS_COLORS = {
        'Bersih': (76, 175, 80),         # Green
        'Sedikit_Kotor': (255, 193, 7),  # Amber
        'Kotor': (255, 152, 0),          # Orange
        'Sangat_Tercemar': (244, 67, 54) # Red
    }
    
    def __init__(
        self,
        model: torch.nn.Module = None,
        checkpoint_path: str = None,
        device: str = "auto",
        use_amp: bool = True,
        input_size: int = 260,
        class_names: List[str] = None,
        # Model config
        backbone: str = "efficientnet_b2",
        num_classes: int = 4
    ):
        """
        Initialize classification predictor.
        
        Args:
            model: Pre-created model
            checkpoint_path: Path to checkpoint
            device: Device to use
            use_amp: Use mixed precision
            input_size: Input image size
            class_names: List of class names
            backbone: Model backbone
            num_classes: Number of classes
        """
        # Create model if not provided
        if model is None and checkpoint_path:
            model = create_classifier(
                backbone=backbone,
                num_classes=num_classes,
                pretrained=False
            )
        
        super().__init__(model, checkpoint_path, device, use_amp)
        
        self.input_size = input_size
        self.class_names = class_names or self.CLASS_NAMES
        self.num_classes = len(self.class_names)
    
    @torch.no_grad()
    def predict(
        self,
        image: Union[np.ndarray, str, Path],
        top_k: int = None
    ) -> Dict:
        """
        Predict water quality.
        
        Args:
            image: Input image
            top_k: Return top K predictions (default: all)
        
        Returns:
            Dict with 'label', 'class_name', 'confidence', 'probabilities'
        """
        # Preprocess
        tensor = self.preprocess_image(image, self.input_size)
        
        # Inference
        with autocast(enabled=self.use_amp):
            output = self.model(tensor)
        
        # Softmax
        probs = F.softmax(output, dim=1).squeeze()
        
        # Get predictions
        confidence, label = torch.max(probs, dim=0)
        
        label_idx = label.item()
        class_name = self.class_names[label_idx]
        
        result = {
            'label': label_idx,
            'class_name': class_name,
            'class_name_display': self.CLASS_NAMES_DISPLAY[label_idx],
            'confidence': confidence.item(),
            'probabilities': {
                name: probs[i].item()
                for i, name in enumerate(self.class_names)
            }
        }
        
        # Top K predictions
        if top_k:
            top_probs, top_indices = torch.topk(probs, min(top_k, self.num_classes))
            result['top_k'] = [
                {
                    'label': idx.item(),
                    'class_name': self.class_names[idx.item()],
                    'probability': prob.item()
                }
                for prob, idx in zip(top_probs, top_indices)
            ]
        
        return result
    
    @torch.no_grad()
    def predict_batch(
        self,
        images: List[Union[np.ndarray, str, Path]]
    ) -> List[Dict]:
        """
        Predict for multiple images.
        
        Args:
            images: List of images
        
        Returns:
            List of prediction dicts
        """
        results = []
        
        for image in images:
            result = self.predict(image)
            results.append(result)
        
        return results
    
    @torch.no_grad()
    def predict_with_tta(
        self,
        image: Union[np.ndarray, str, Path]
    ) -> Dict:
        """
        Predict with test-time augmentation.
        
        Averages predictions from original + flipped versions.
        """
        # Preprocess
        tensor = self.preprocess_image(image, self.input_size)
        
        all_probs = []
        
        # Original
        with autocast(enabled=self.use_amp):
            out1 = F.softmax(self.model(tensor), dim=1)
        all_probs.append(out1)
        
        # Horizontal flip
        tensor_hflip = torch.flip(tensor, dims=[3])
        with autocast(enabled=self.use_amp):
            out2 = F.softmax(self.model(tensor_hflip), dim=1)
        all_probs.append(out2)
        
        # Vertical flip
        tensor_vflip = torch.flip(tensor, dims=[2])
        with autocast(enabled=self.use_amp):
            out3 = F.softmax(self.model(tensor_vflip), dim=1)
        all_probs.append(out3)
        
        # Average
        probs = torch.stack(all_probs).mean(dim=0).squeeze()
        
        confidence, label = torch.max(probs, dim=0)
        label_idx = label.item()
        
        return {
            'label': label_idx,
            'class_name': self.class_names[label_idx],
            'class_name_display': self.CLASS_NAMES_DISPLAY[label_idx],
            'confidence': confidence.item(),
            'probabilities': {
                name: probs[i].item()
                for i, name in enumerate(self.class_names)
            }
        }
    
    def get_class_color(self, class_name: str) -> tuple:
        """Get color for class."""
        return self.CLASS_COLORS.get(class_name, (128, 128, 128))
    
    def get_quality_description(self, class_name: str) -> str:
        """Get description for water quality class."""
        descriptions = {
            'Bersih': 'Air dalam kondisi bersih dan layak untuk digunakan.',
            'Sedikit_Kotor': 'Air sedikit keruh, mungkin perlu penyaringan ringan.',
            'Kotor': 'Air tercemar, tidak disarankan untuk konsumsi langsung.',
            'Sangat_Tercemar': 'Air sangat tercemar, berbahaya untuk kesehatan.'
        }
        return descriptions.get(class_name, 'Kondisi tidak diketahui.')


# Testing
if __name__ == "__main__":
    print("Testing ClassificationPredictor...")
    
    # Create model
    model = create_classifier(
        backbone="efficientnet_b2",
        num_classes=4,
        pretrained=True
    )
    
    predictor = ClassificationPredictor(
        model=model,
        input_size=260
    )
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Predict
    result = predictor.predict(dummy_image, top_k=3)
    
    print(f"Predicted class: {result['class_name']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Probabilities: {result['probabilities']}")
    print(f"Top 3: {result['top_k']}")
    
    # Test TTA
    result_tta = predictor.predict_with_tta(dummy_image)
    print(f"\nTTA prediction: {result_tta['class_name']} ({result_tta['confidence']:.2%})")
    
    print("\n✓ ClassificationPredictor test passed!")