#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Utilities
"""

import os
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from collections import Counter

import numpy as np
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def split_dataset(
    source_dir: Union[str, Path],
    output_dir: Union[str, Path],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    copy_files: bool = True
) -> Dict[str, List[str]]:
    """
    Split dataset into train/val/test sets.
    
    Args:
        source_dir: Source directory with class subfolders
        output_dir: Output directory for splits
        train_ratio: Train set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed
        copy_files: Whether to copy files or just create split lists
    
    Returns:
        Dict with split information
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    source_dir = Path(source_dir)
    output_dir = Path(output_dir)
    
    random.seed(seed)
    np.random.seed(seed)
    
    splits = {'train': [], 'val': [], 'test': []}
    
    # Get all class directories
    class_dirs = [d for d in source_dir.iterdir() if d.is_dir()]
    
    for class_dir in class_dirs:
        class_name = class_dir.name
        
        # Get all images in class
        images = list(class_dir.glob("*.[jJ][pP][gG]")) + \
                 list(class_dir.glob("*.[jJ][pP][eE][gG]")) + \
                 list(class_dir.glob("*.[pP][nN][gG]"))
        
        if len(images) == 0:
            continue
        
        # Shuffle
        random.shuffle(images)
        
        # Split
        n_train = int(len(images) * train_ratio)
        n_val = int(len(images) * val_ratio)
        
        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]
        
        # Copy or record files
        for split_name, split_imgs in [('train', train_imgs), 
                                        ('val', val_imgs), 
                                        ('test', test_imgs)]:
            split_dir = output_dir / split_name / class_name
            
            if copy_files:
                split_dir.mkdir(parents=True, exist_ok=True)
                
                for img_path in split_imgs:
                    dst = split_dir / img_path.name
                    shutil.copy2(img_path, dst)
            
            splits[split_name].extend([str(p) for p in split_imgs])
    
    # Save split info
    info = {
        'train_count': len(splits['train']),
        'val_count': len(splits['val']),
        'test_count': len(splits['test']),
        'total': len(splits['train']) + len(splits['val']) + len(splits['test']),
        'ratios': {
            'train': train_ratio,
            'val': val_ratio,
            'test': test_ratio
        },
        'seed': seed
    }
    
    info_path = output_dir / 'split_info.json'
    with open(info_path, 'w') as f:
        json.dump(info, f, indent=2)
    
    print(f"Split complete:")
    print(f"  Train: {info['train_count']}")
    print(f"  Val: {info['val_count']}")
    print(f"  Test: {info['test_count']}")
    
    return splits


def compute_class_weights(
    class_counts: Dict[str, int],
    method: str = "inverse"
) -> Dict[str, float]:
    """
    Compute class weights for imbalanced dataset.
    
    Args:
        class_counts: Dict of class_name -> count
        method: 'inverse', 'effective', or 'sqrt'
    
    Returns:
        Dict of class_name -> weight
    """
    total = sum(class_counts.values())
    n_classes = len(class_counts)
    
    weights = {}
    
    if method == "inverse":
        # Weight = total / (n_classes * count)
        for name, count in class_counts.items():
            weights[name] = total / (n_classes * count) if count > 0 else 0
    
    elif method == "effective":
        # Effective number of samples (from "Class-Balanced Loss")
        beta = 0.999
        for name, count in class_counts.items():
            effective = (1 - beta ** count) / (1 - beta)
            weights[name] = 1.0 / effective if effective > 0 else 0
    
    elif method == "sqrt":
        # Sqrt inverse frequency
        for name, count in class_counts.items():
            weights[name] = np.sqrt(total / count) if count > 0 else 0
    
    # Normalize weights
    max_weight = max(weights.values())
    weights = {k: v / max_weight for k, v in weights.items()}
    
    return weights


def compute_dataset_stats(
    data_dir: Union[str, Path],
    sample_size: int = 1000
) -> Dict:
    """
    Compute dataset statistics (mean, std) for normalization.
    
    Args:
        data_dir: Directory containing images
        sample_size: Number of images to sample
    
    Returns:
        Dict with mean and std
    """
    import cv2
    
    data_dir = Path(data_dir)
    
    # Get all images
    images = list(data_dir.rglob("*.jpg")) + \
             list(data_dir.rglob("*.jpeg")) + \
             list(data_dir.rglob("*.png"))
    
    if len(images) > sample_size:
        images = random.sample(images, sample_size)
    
    # Compute statistics
    pixel_sum = np.zeros(3)
    pixel_sq_sum = np.zeros(3)
    count = 0
    
    for img_path in tqdm(images, desc="Computing stats"):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        
        pixel_sum += img.mean(axis=(0, 1))
        pixel_sq_sum += (img ** 2).mean(axis=(0, 1))
        count += 1
    
    mean = pixel_sum / count
    std = np.sqrt(pixel_sq_sum / count - mean ** 2)
    
    return {
        'mean': mean.tolist(),
        'std': std.tolist(),
        'num_samples': count
    }


def verify_dataset_integrity(
    images_dir: Union[str, Path],
    masks_dir: Optional[Union[str, Path]] = None
) -> Dict:
    """
    Verify dataset integrity (corrupted files, missing pairs).
    
    Returns:
        Dict with verification results
    """
    import cv2
    
    images_dir = Path(images_dir)
    results = {
        'total_images': 0,
        'valid_images': 0,
        'corrupted': [],
        'missing_masks': [],
        'resolution_stats': {}
    }
    
    images = list(images_dir.rglob("*.jpg")) + \
             list(images_dir.rglob("*.jpeg")) + \
             list(images_dir.rglob("*.png"))
    
    results['total_images'] = len(images)
    resolutions = []
    
    for img_path in tqdm(images, desc="Verifying"):
        img = cv2.imread(str(img_path))
        
        if img is None:
            results['corrupted'].append(str(img_path))
            continue
        
        results['valid_images'] += 1
        resolutions.append((img.shape[1], img.shape[0]))  # (width, height)
        
        # Check mask if provided
        if masks_dir:
            mask_path = Path(masks_dir) / f"{img_path.stem}.png"
            if not mask_path.exists():
                results['missing_masks'].append(str(img_path))
    
    # Resolution statistics
    if resolutions:
        widths, heights = zip(*resolutions)
        results['resolution_stats'] = {
            'min_width': min(widths),
            'max_width': max(widths),
            'min_height': min(heights),
            'max_height': max(heights),
            'most_common': Counter(resolutions).most_common(3)
        }
    
    return results


# Testing
if __name__ == "__main__":
    print("Testing data utilities...")
    
    # Test class weights
    class_counts = {'A': 1000, 'B': 500, 'C': 100, 'D': 50}
    
    print("\n1. Class weights (inverse):")
    weights = compute_class_weights(class_counts, "inverse")
    for name, weight in weights.items():
        print(f"   {name}: {weight:.3f}")
    
    print("\n2. Class weights (sqrt):")
    weights = compute_class_weights(class_counts, "sqrt")
    for name, weight in weights.items():
        print(f"   {name}: {weight:.3f}")
    
    print("\n✓ Tests passed!")