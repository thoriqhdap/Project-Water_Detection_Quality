#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Base Predictor Class
"""

from typing import Dict, Optional, Union
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import cv2


class BasePredictor:
    """
    Base class untuk inference.
    
    Handles:
    - Model loading
    - Device management
    - Image preprocessing
    """
    
    def __init__(
        self,
        model: nn.Module = None,
        checkpoint_path: str = None,
        device: str = "auto",
        use_amp: bool = True
    ):
        """
        Initialize predictor.
        
        Args:
            model: PyTorch model (optional if loading from checkpoint)
            checkpoint_path: Path to checkpoint file
            device: 'cuda', 'cpu', or 'auto'
            use_amp: Use automatic mixed precision
        """
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.use_amp = use_amp and self.device.type == "cuda"
        
        # Load model
        self.model = model
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        if self.model is not None:
            self.model = self.model.to(self.device)
            self.model.eval()
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if self.model is not None:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"✓ Loaded checkpoint from {checkpoint_path}")
        
        return checkpoint
    
    def preprocess_image(
        self,
        image: Union[np.ndarray, str, Path],
        target_size: int = 512
    ) -> torch.Tensor:
        """
        Preprocess image for inference.
        
        Args:
            image: Image array (H, W, 3) BGR/RGB or path
            target_size: Target size
        
        Returns:
            Tensor (1, 3, H, W)
        """
        # Load if path
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise FileNotFoundError(f"Cannot load image: {image}")
        
        # Convert BGR to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Assume BGR from cv2
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Store original size
        self.original_size = image.shape[:2]  # (H, W)
        
        # Resize
        image = cv2.resize(image, (target_size, target_size))
        
        # Normalize (ImageNet stats)
        image = image.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = (image - mean) / std
        
        # To tensor (H, W, C) -> (C, H, W) -> (1, C, H, W)
        tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        tensor = tensor.unsqueeze(0)
        
        return tensor.to(self.device)
    
    def postprocess(self, output: torch.Tensor) -> np.ndarray:
        """
        Postprocess model output. Override in subclass.
        """
        raise NotImplementedError
    
    @torch.no_grad()
    def predict(self, image: Union[np.ndarray, str, Path]) -> Dict:
        """
        Run inference on image. Override in subclass.
        """
        raise NotImplementedError
    
    def __call__(self, image: Union[np.ndarray, str, Path]) -> Dict:
        """Alias for predict."""
        return self.predict(image)