#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Base Dataset Class
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Union, Optional, List
from torch.utils.data import Dataset
import albumentations as A


class BaseDataset(Dataset):
    """Base dataset class dengan common functionality."""
    
    VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    def __init__(
        self,
        root_dir: Union[str, Path],
        transform: Optional[A.Compose] = None,
        image_size: int = 512
    ):
        """
        Initialize base dataset.
        
        Args:
            root_dir: Root directory containing data
            transform: Albumentations transform pipeline
            image_size: Target image size
        """
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.image_size = image_size
    
    def _load_image(self, path: Union[str, Path]) -> np.ndarray:
        """Load image as RGB numpy array."""
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Cannot load image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    
    def _load_mask(self, path: Union[str, Path]) -> np.ndarray:
        """Load mask as grayscale numpy array."""
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Cannot load mask: {path}")
        return mask
    
    def _get_image_files(self, directory: Path) -> List[Path]:
        """Get list of valid image files in directory."""
        if not directory.exists():
            return []
        
        files = []
        for f in directory.iterdir():
            if f.suffix.lower() in self.VALID_EXTENSIONS:
                files.append(f)
        
        return sorted(files)
    
    def __len__(self) -> int:
        raise NotImplementedError
    
    def __getitem__(self, idx: int):
        raise NotImplementedError