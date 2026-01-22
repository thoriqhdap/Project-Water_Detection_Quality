#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Water Quality Classification Dataset
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
from torch.utils.data import DataLoader, WeightedRandomSampler
import albumentations as A

from .base_dataset import BaseDataset


class WaterClassificationDataset(BaseDataset):
    """
    Dataset untuk water quality classification.
    
    Struktur folder (ImageFolder style):
        root_dir/
            Bersih/
                img_001.jpg
                img_002.jpg
            Sedikit_Kotor/
                img_001.jpg
            Kotor/
                ...
            Sangat_Tercemar/
                ...
    """
    
    DEFAULT_CLASS_NAMES = ['Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar']
    
    def __init__(
        self,
        root_dir: Union[str, Path],
        transform: Optional[A.Compose] = None,
        image_size: int = 260,
        class_names: Optional[List[str]] = None
    ):
        """
        Initialize classification dataset.
        
        Args:
            root_dir: Root directory with class subfolders
            transform: Albumentations transform pipeline
            image_size: Target image size
            class_names: List of class names (folder names)
        """
        super().__init__(root_dir, transform, image_size)
        
        self.class_names = class_names or self.DEFAULT_CLASS_NAMES
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        self.num_classes = len(self.class_names)
        
        # Get samples (image_path, label)
        self.samples = self._get_samples()
        
        # Compute class distribution
        self.class_counts = self._compute_class_counts()
        
        if len(self.samples) == 0:
            print(f"Warning: No images found in {root_dir}")
        else:
            print(f"Loaded {len(self.samples)} images")
            print(f"Class distribution: {self.class_counts}")
    
    def _get_samples(self) -> List[Tuple[Path, int]]:
        """Get list of (image_path, label) tuples."""
        samples = []
        
        for class_name in self.class_names:
            class_dir = self.root_dir / class_name
            
            # Try case-insensitive match
            if not class_dir.exists():
                for d in self.root_dir.iterdir():
                    if d.is_dir() and d.name.lower() == class_name.lower():
                        class_dir = d
                        break
            
            if not class_dir.exists():
                print(f"Warning: Class directory not found: {class_name}")
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            for img_path in self._get_image_files(class_dir):
                samples.append((img_path, class_idx))
        
        return samples
    
    def _compute_class_counts(self) -> Dict[str, int]:
        """Compute number of samples per class."""
        counts = {name: 0 for name in self.class_names}
        for _, label in self.samples:
            class_name = self.idx_to_class[label]
            counts[class_name] += 1
        return counts
    
    def get_class_weights(self) -> torch.Tensor:
        """
        Compute class weights for imbalanced data.
        Weight = total_samples / (num_classes * class_count)
        """
        counts = [self.class_counts.get(name, 1) for name in self.class_names]
        total = sum(counts)
        weights = [total / (len(counts) * c) if c > 0 else 0 for c in counts]
        return torch.tensor(weights, dtype=torch.float32)
    
    def get_sample_weights(self) -> List[float]:
        """Get weight for each sample (for WeightedRandomSampler)."""
        class_weights = self.get_class_weights()
        return [class_weights[label].item() for _, label in self.samples]
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, str, int]]:
        """
        Get item by index.
        
        Returns:
            Dict with keys: 'image', 'label', 'class_name', 'filename'
        """
        img_path, label = self.samples[idx]
        
        # Load image
        image = self._load_image(img_path)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            # Default: resize and convert to tensor
            image = cv2.resize(image, (self.image_size, self.image_size))
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        
        return {
            'image': image,
            'label': label,
            'class_name': self.idx_to_class[label],
            'filename': img_path.name
        }
    
    def get_sample(self, idx: int) -> Tuple[np.ndarray, int, str]:
        """Get raw image without transforms (for visualization)."""
        img_path, label = self.samples[idx]
        image = self._load_image(img_path)
        return image, label, self.idx_to_class[label]


def create_classification_dataloader(
    root_dir: str,
    transform: A.Compose,
    batch_size: int = 16,
    shuffle: bool = True,
    num_workers: int = 2,
    pin_memory: bool = True,
    use_weighted_sampler: bool = False,
    class_names: Optional[List[str]] = None
) -> DataLoader:
    """Create DataLoader for classification dataset."""
    
    dataset = WaterClassificationDataset(
        root_dir=root_dir,
        transform=transform,
        class_names=class_names
    )
    
    sampler = None
    if use_weighted_sampler and shuffle:
        sample_weights = dataset.get_sample_weights()
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        shuffle = False  # Can't use both sampler and shuffle
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=shuffle
    )
    
    return dataloader


# Testing
if __name__ == "__main__":
    print("Testing WaterClassificationDataset...")
    
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        root = Path(tmpdir)
        
        # Create class directories with dummy images
        class_names = ['Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar']
        
        for i, class_name in enumerate(class_names):
            class_dir = root / class_name
            class_dir.mkdir()
            
            # Create dummy images (more for some classes to test imbalance)
            num_images = (i + 1) * 3
            for j in range(num_images):
                img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
                cv2.imwrite(str(class_dir / f"img_{j:03d}.jpg"), img)
        
        # Test dataset
        dataset = WaterClassificationDataset(root)
        print(f"Dataset size: {len(dataset)}")
        print(f"Num classes: {dataset.num_classes}")
        print(f"Class weights: {dataset.get_class_weights()}")
        
        sample = dataset[0]
        print(f"Image shape: {sample['image'].shape}")
        print(f"Label: {sample['label']}")
        print(f"Class name: {sample['class_name']}")
    
    print("✓ Test passed!")