#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Preprocess Classification Data

Preprocessing untuk water quality classification dataset:
- Organize into class folders
- Resize images
- Create train/val/test splits
- Compute class statistics
"""

import sys
import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List
from collections import Counter

import cv2
import numpy as np
from tqdm import tqdm


# Class mapping (standardize class names)
CLASS_MAPPING = {
    # Clean water
    'clean': 'Bersih',
    'bersih': 'Bersih',
    'clear': 'Bersih',
    'good': 'Bersih',
    
    # Slightly dirty
    'slightly_dirty': 'Sedikit_Kotor',
    'sedikit_kotor': 'Sedikit_Kotor',
    'moderate': 'Sedikit_Kotor',
    'turbid': 'Sedikit_Kotor',
    
    # Dirty
    'dirty': 'Kotor',
    'kotor': 'Kotor',
    'polluted': 'Kotor',
    'contaminated': 'Kotor',
    
    # Severely polluted
    'very_dirty': 'Sangat_Tercemar',
    'sangat_kotor': 'Sangat_Tercemar',
    'sangat_tercemar': 'Sangat_Tercemar',
    'severe': 'Sangat_Tercemar',
    'heavily_polluted': 'Sangat_Tercemar',
}

STANDARD_CLASSES = ['Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar']


def normalize_class_name(name: str) -> str:
    """Normalize class name to standard format."""
    name_lower = name.lower().strip().replace(' ', '_').replace('-', '_')
    return CLASS_MAPPING.get(name_lower, name)


def find_images_in_directory(
    directory: Path,
    recursive: bool = True
) -> List[Path]:
    """Find all image files in directory."""
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    if recursive:
        files = list(directory.rglob("*"))
    else:
        files = list(directory.iterdir())
    
    images = [f for f in files if f.suffix.lower() in valid_exts]
    return images


def get_class_from_path(img_path: Path) -> str:
    """Extract class name from image path."""
    # Try parent directory name
    parent_name = img_path.parent.name
    normalized = normalize_class_name(parent_name)
    
    if normalized in STANDARD_CLASSES:
        return normalized
    
    # Try grandparent directory
    grandparent_name = img_path.parent.parent.name
    normalized = normalize_class_name(grandparent_name)
    
    if normalized in STANDARD_CLASSES:
        return normalized
    
    # Try filename prefix
    filename = img_path.stem.lower()
    for key, value in CLASS_MAPPING.items():
        if key in filename:
            return value
    
    return None


def process_image(
    img_path: Path,
    output_path: Path,
    target_size: int = 260
) -> bool:
    """Process and save single image."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return False
        
        # Resize
        img_resized = cv2.resize(img, (target_size, target_size))
        
        # Save
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), img_resized)
        
        return True
    except Exception as e:
        print(f"Error processing {img_path}: {e}")
        return False


def preprocess_dataset(
    raw_dir: Path,
    output_dir: Path,
    target_size: int = 260,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Dict:
    """
    Preprocess classification dataset.
    
    Returns:
        Processing statistics
    """
    random.seed(seed)
    np.random.seed(seed)
    
    print(f"\n📁 Processing: {raw_dir}")
    
    # Find all images and classify them
    images = find_images_in_directory(raw_dir)
    print(f"  Found {len(images)} images")
    
    # Group by class
    class_images = {cls: [] for cls in STANDARD_CLASSES}
    unknown = []
    
    for img_path in images:
        class_name = get_class_from_path(img_path)
        
        if class_name and class_name in STANDARD_CLASSES:
            class_images[class_name].append(img_path)
        else:
            unknown.append(img_path)
    
    # Print class distribution
    print("  Class distribution:")
    for cls, imgs in class_images.items():
        print(f"    {cls}: {len(imgs)}")
    
    if unknown:
        print(f"    Unknown: {len(unknown)}")
    
    # Process and split each class
    stats = {
        "total": sum(len(imgs) for imgs in class_images.values()),
        "per_class": {},
        "splits": {"train": 0, "val": 0, "test": 0},
        "processed": 0,
        "errors": 0,
    }
    
    for class_name, images in class_images.items():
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
        
        stats["per_class"][class_name] = {
            "total": len(images),
            "train": len(train_imgs),
            "val": len(val_imgs),
            "test": len(test_imgs),
        }
        
        # Process each split
        for split_name, split_imgs in [
            ("train", train_imgs),
            ("val", val_imgs),
            ("test", test_imgs)
        ]:
            split_dir = output_dir / "splits" / split_name / class_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            for idx, img_path in enumerate(tqdm(
                split_imgs, 
                desc=f"  {class_name}/{split_name}",
                leave=False
            )):
                output_name = f"{class_name}_{idx:04d}{img_path.suffix}"
                output_path = split_dir / output_name
                
                if process_image(img_path, output_path, target_size):
                    stats["processed"] += 1
                    stats["splits"][split_name] += 1
                else:
                    stats["errors"] += 1
    
    return stats


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Preprocess classification data")
    
    parser.add_argument(
        "--raw-dir", "-r",
        type=str,
        default="data/raw/classification",
        help="Raw data directory"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="data/processed/classification",
        help="Output directory"
    )
    parser.add_argument(
        "--size", "-s",
        type=int,
        default=260,
        help="Target image size"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    
    args = parser.parse_args()
    
    raw_dir = Path(args.raw_dir)
    output_dir = Path(args.output_dir)
    
    print("=" * 60)
    print("PREPROCESSING CLASSIFICATION DATA")
    print("=" * 60)
    print(f"Raw directory: {raw_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Target size: {args.size}x{args.size}")
    
    # Process each dataset subdirectory
    all_stats = {}
    
    if raw_dir.exists():
        subdirs = [d for d in raw_dir.iterdir() if d.is_dir()]
        
        if subdirs:
            for subdir in subdirs:
                stats = preprocess_dataset(
                    subdir,
                    output_dir,
                    target_size=args.size,
                    seed=args.seed
                )
                if stats and stats.get("processed", 0) > 0:
                    all_stats[subdir.name] = stats
        else:
            # Process raw_dir directly
            stats = preprocess_dataset(
                raw_dir,
                output_dir,
                target_size=args.size,
                seed=args.seed
            )
            if stats and stats.get("processed", 0) > 0:
                all_stats["main"] = stats
    else:
        print(f"✗ Raw directory not found: {raw_dir}")
        return 1
    
    # Calculate totals
    total_stats = {
        "total_processed": sum(s.get('processed', 0) for s in all_stats.values()),
        "total_errors": sum(s.get('errors', 0) for s in all_stats.values()),
        "class_totals": {cls: 0 for cls in STANDARD_CLASSES},
        "split_totals": {"train": 0, "val": 0, "test": 0},
    }
    
    for stats in all_stats.values():
        for cls, cls_stats in stats.get("per_class", {}).items():
            total_stats["class_totals"][cls] += cls_stats.get("total", 0)
        for split, count in stats.get("splits", {}).items():
            total_stats["split_totals"][split] += count
    
    # Compute class weights
    total_samples = sum(total_stats["class_totals"].values())
    n_classes = len(STANDARD_CLASSES)
    
    class_weights = {}
    for cls, count in total_stats["class_totals"].items():
        if count > 0:
            weight = total_samples / (n_classes * count)
            class_weights[cls] = round(weight, 4)
        else:
            class_weights[cls] = 0.0
    
    total_stats["class_weights"] = class_weights
    
    # Save statistics
    stats_path = output_dir / "preprocessing_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(total_stats, f, indent=2)
    
    # Save class weights separately
    weights_path = Path("data/metadata/class_weights.json")
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    with open(weights_path, 'w') as f:
        json.dump(class_weights, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    
    print(f"\nTotal processed: {total_stats['total_processed']}")
    print(f"Total errors: {total_stats['total_errors']}")
    
    print("\nClass distribution:")
    for cls, count in total_stats["class_totals"].items():
        weight = class_weights.get(cls, 0)
        print(f"  {cls}: {count} (weight: {weight:.2f})")
    
    print("\nSplit distribution:")
    for split, count in total_stats["split_totals"].items():
        print(f"  {split}: {count}")
    
    print(f"\nStats saved to: {stats_path}")
    print(f"Class weights saved to: {weights_path}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())