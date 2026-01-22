#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Water Segmentation Dataset
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
import albumentations as A
from albumentations.pytorch import ToTensorV2

from .base_dataset import BaseDataset


class WaterSegmentationDataset(BaseDataset):
    """
    Dataset untuk water segmentation.
    
    Struktur folder:
        root_dir/
            images/
                image_001.jpg
                image_002.jpg
            masks/
                image_001.png
                image_002.png
    
    Atau dengan split files:
        root_dir/
            images/
            masks/
            splits/
                train.txt
                val.txt
                test.txt
    """
    
    def __init__(
        self,
        images_dir: Union[str, Path],
        masks_dir: Union[str, Path],
        transform: Optional[A.Compose] = None,
        image_size: int = 512,
        split_file: Optional[Union[str, Path]] = None,
        mask_threshold: float = 127.5
    ):
        """
        Initialize segmentation dataset.
        
        Args:
            images_dir: Directory containing images
            masks_dir: Directory containing masks
            transform: Albumentations transform pipeline
            image_size: Target image size
            split_file: Optional file with list of image names
            mask_threshold: Threshold for binarizing masks
        """
        super().__init__(images_dir, transform, image_size)
        
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.mask_threshold = mask_threshold
        
        # Get list of images
        if split_file and Path(split_file).exists():
            self.image_files = self._load_from_split_file(split_file)
        else:
            self.image_files = self._get_paired_files()
        
        if len(self.image_files) == 0:
            print(f"Warning: No images found in {images_dir}")
    
    def _load_from_split_file(self, split_file: Union[str, Path]) -> List[Path]:
        """Load image list from split file."""
        files = []
        with open(split_file, 'r') as f:
            for line in f:
                name = line.strip()
                if not name:
                    continue
                
                # Find image file
                for ext in self.VALID_EXTENSIONS:
                    img_path = self.images_dir / f"{name}{ext}"
                    if img_path.exists():
                        files.append(img_path)
                        break
        
        return files
    
    def _get_paired_files(self) -> List[Path]:
        """Get list of image files with corresponding masks."""
        image_files = []
        
        for img_path in self._get_image_files(self.images_dir):
            # Check if corresponding mask exists
            mask_candidates = [
                self.masks_dir / f"{img_path.stem}.png",
                self.masks_dir / f"{img_path.stem}_mask.png",
                self.masks_dir / f"{img_path.stem}{img_path.suffix}",
            ]
            
            mask_found = False
            for mask_path in mask_candidates:
                if mask_path.exists():
                    mask_found = True
                    break
            
            if mask_found:
                image_files.append(img_path)
        
        return image_files
    
    def _find_mask(self, img_path: Path) -> Path:
        """Find corresponding mask for image."""
        mask_candidates = [
            self.masks_dir / f"{img_path.stem}.png",
            self.masks_dir / f"{img_path.stem}_mask.png",
            self.masks_dir / f"{img_path.stem}{img_path.suffix}",
        ]
        
        for mask_path in mask_candidates:
            if mask_path.exists():
                return mask_path
        
        raise FileNotFoundError(f"No mask found for {img_path.name}")
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get item by index.
        
        Returns:
            Dict with keys: 'image', 'mask', 'filename'
        """
        img_path = self.image_files[idx]
        mask_path = self._find_mask(img_path)
        
        # Load image and mask
        image = self._load_image(img_path)
        mask = self._load_mask(mask_path)
        
        # Binarize mask (0 or 1)
        mask = (mask > self.mask_threshold).astype(np.float32)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']
        else:
            # Default: resize and convert to tensor
            image = cv2.resize(image, (self.image_size, self.image_size))
            mask = cv2.resize(mask, (self.image_size, self.image_size),
                            interpolation=cv2.INTER_NEAREST)
            
            # Normalize and convert to tensor
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).float()
        
        # Ensure mask has channel dimension: (H, W) -> (1, H, W)
        if mask.ndim == 2:
            mask = mask.unsqueeze(0)
        
        return {
            'image': image,
            'mask': mask,
            'filename': img_path.name
        }
    
    def get_sample(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Get raw image and mask without transforms (for visualization)."""
        img_path = self.image_files[idx]
        mask_path = self._find_mask(img_path)
        
        image = self._load_image(img_path)
        mask = self._load_mask(mask_path)
        
        return image, mask


def create_segmentation_dataloader(
    images_dir: str,
    masks_dir: str,
    transform: A.Compose,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 2,
    pin_memory: bool = True,
    split_file: Optional[str] = None
):
    """Create DataLoader for segmentation dataset."""
    from torch.utils.data import DataLoader
    
    dataset = WaterSegmentationDataset(
        images_dir=images_dir,
        masks_dir=masks_dir,
        transform=transform,
        split_file=split_file
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=shuffle  # Drop last for training
    )
    
    return dataloader


# Testing
if __name__ == "__main__":
    print("Testing WaterSegmentationDataset...")
    
    # Create dummy data for testing
    import tempfile
    import os
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create directories
        img_dir = Path(tmpdir) / "images"
        mask_dir = Path(tmpdir) / "masks"
        img_dir.mkdir()
        mask_dir.mkdir()
        
        # Create dummy images and masks
        for i in range(5):
            img = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
            mask = np.random.randint(0, 2, (256, 256), dtype=np.uint8) * 255
            
            cv2.imwrite(str(img_dir / f"img_{i:03d}.jpg"), img)
            cv2.imwrite(str(mask_dir / f"img_{i:03d}.png"), mask)
        
        # Test dataset
        dataset = WaterSegmentationDataset(img_dir, mask_dir)
        print(f"Dataset size: {len(dataset)}")
        
        sample = dataset[0]
        print(f"Image shape: {sample['image'].shape}")
        print(f"Mask shape: {sample['mask'].shape}")
        print(f"Filename: {sample['filename']}")
    
    print("✓ Test passed!")