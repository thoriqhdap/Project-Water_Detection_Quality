#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Preprocess Segmentation Data

Preprocessing untuk water segmentation dataset:
- Resize images dan masks
- Create train/val/test splits
- Verify mask validity
"""

import sys
import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from sklearn.model_selection import train_test_split


def find_image_mask_pairs(
    images_dir: Path,
    masks_dir: Path
) -> List[Tuple[Path, Path]]:
    """Find matching image-mask pairs."""
    pairs = []
    
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    
    for img_path in images_dir.iterdir():
        if img_path.suffix.lower() not in valid_exts:
            continue
        
        # Find corresponding mask
        mask_candidates = [
            masks_dir / f"{img_path.stem}.png",
            masks_dir / f"{img_path.stem}_mask.png",
            masks_dir / f"{img_path.stem}{img_path.suffix}",
        ]
        
        for mask_path in mask_candidates:
            if mask_path.exists():
                pairs.append((img_path, mask_path))
                break
    
    return pairs


def process_image_mask(
    img_path: Path,
    mask_path: Path,
    output_img_dir: Path,
    output_mask_dir: Path,
    target_size: int = 512,
    mask_threshold: int = 127
) -> Dict:
    """
    Process single image-mask pair.
    
    Returns:
        Dict with processing info
    """
    # Load image
    img = cv2.imread(str(img_path))
    if img is None:
        return {"status": "error", "message": f"Cannot load image: {img_path}"}
    
    # Load mask
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return {"status": "error", "message": f"Cannot load mask: {mask_path}"}
    
    # Resize
    img_resized = cv2.resize(img, (target_size, target_size))
    mask_resized = cv2.resize(mask, (target_size, target_size), 
                              interpolation=cv2.INTER_NEAREST)
    
    # Binarize mask
    mask_binary = (mask_resized > mask_threshold).astype(np.uint8) * 255
    
    # Calculate statistics
    water_ratio = (mask_binary > 0).sum() / mask_binary.size
    
    # Save
    output_name = img_path.stem + ".png"
    
    output_img_path = output_img_dir / output_name
    output_mask_path = output_mask_dir / output_name
    
    cv2.imwrite(str(output_img_path), img_resized)
    cv2.imwrite(str(output_mask_path), mask_binary)
    
    return {
        "status": "success",
        "original_size": (img.shape[1], img.shape[0]),
        "water_ratio": water_ratio,
        "output_img": str(output_img_path),
        "output_mask": str(output_mask_path),
    }


def preprocess_dataset(
    raw_dir: Path,
    output_dir: Path,
    target_size: int = 512,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Dict:
    """
    Preprocess segmentation dataset.
    
    Args:
        raw_dir: Raw data directory
        output_dir: Output directory
        target_size: Target image size
        train_ratio: Training set ratio
        val_ratio: Validation set ratio
        test_ratio: Test set ratio
        seed: Random seed
    
    Returns:
        Processing statistics
    """
    random.seed(seed)
    np.random.seed(seed)
    
    print(f"\n📁 Processing: {raw_dir}")
    
    # Find images and masks directories
    images_dir = None
    masks_dir = None
    
    for subdir in raw_dir.iterdir():
        if subdir.is_dir():
            name_lower = subdir.name.lower()
            if 'image' in name_lower or 'img' in name_lower:
                images_dir = subdir
            elif 'mask' in name_lower or 'label' in name_lower or 'annotation' in name_lower:
                masks_dir = subdir
    
    if images_dir is None or masks_dir is None:
        # Try root directory structure
        if (raw_dir / "images").exists() and (raw_dir / "masks").exists():
            images_dir = raw_dir / "images"
            masks_dir = raw_dir / "masks"
        else:
            print(f"  ✗ Cannot find images/masks directories in {raw_dir}")
            return {}
    
    print(f"  Images: {images_dir}")
    print(f"  Masks: {masks_dir}")
    
    # Find pairs
    pairs = find_image_mask_pairs(images_dir, masks_dir)
    print(f"  Found {len(pairs)} image-mask pairs")
    
    if len(pairs) == 0:
        return {}
    
    # Split data
    random.shuffle(pairs)
    
    n_train = int(len(pairs) * train_ratio)
    n_val = int(len(pairs) * val_ratio)
    
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:n_train + n_val]
    test_pairs = pairs[n_train + n_val:]
    
    print(f"  Split: train={len(train_pairs)}, val={len(val_pairs)}, test={len(test_pairs)}")
    
    # Process each split
    stats = {
        "total": len(pairs),
        "train": len(train_pairs),
        "val": len(val_pairs),
        "test": len(test_pairs),
        "water_ratios": [],
        "processed": 0,
        "errors": 0,
    }
    
    for split_name, split_pairs in [
        ("train", train_pairs),
        ("val", val_pairs),
        ("test", test_pairs)
    ]:
        output_img_dir = output_dir / split_name / "images"
        output_mask_dir = output_dir / split_name / "masks"
        
        output_img_dir.mkdir(parents=True, exist_ok=True)
        output_mask_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path, mask_path in tqdm(split_pairs, desc=f"  {split_name}"):
            result = process_image_mask(
                img_path, mask_path,
                output_img_dir, output_mask_dir,
                target_size=target_size
            )
            
            if result["status"] == "success":
                stats["processed"] += 1
                stats["water_ratios"].append(result["water_ratio"])
            else:
                stats["errors"] += 1
                print(f"    ⚠ {result['message']}")
    
    # Calculate stats
    if stats["water_ratios"]:
        stats["water_ratio_mean"] = np.mean(stats["water_ratios"])
        stats["water_ratio_std"] = np.std(stats["water_ratios"])
    
    return stats


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Preprocess segmentation data")
    
    parser.add_argument(
        "--raw-dir", "-r",
        type=str,
        default="data/raw/segmentation",
        help="Raw data directory"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="data/processed/segmentation",
        help="Output directory"
    )
    parser.add_argument(
        "--size", "-s",
        type=int,
        default=512,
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
    print("PREPROCESSING SEGMENTATION DATA")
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
                if stats:
                    all_stats[subdir.name] = stats
        else:
            # Process raw_dir directly
            stats = preprocess_dataset(
                raw_dir,
                output_dir,
                target_size=args.size,
                seed=args.seed
            )
            if stats:
                all_stats["main"] = stats
    else:
        print(f"✗ Raw directory not found: {raw_dir}")
        return 1
    
    # Save statistics
    stats_path = output_dir / "preprocessing_stats.json"
    with open(stats_path, 'w') as f:
        # Convert numpy types
        def convert(obj):
            if isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, list):
                return [convert(i) for i in obj]
            return obj
        
        clean_stats = {k: {kk: convert(vv) for kk, vv in v.items() if kk != 'water_ratios'} 
                       for k, v in all_stats.items()}
        json.dump(clean_stats, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETE")
    print("=" * 60)
    
    total_processed = sum(s.get('processed', 0) for s in all_stats.values())
    total_errors = sum(s.get('errors', 0) for s in all_stats.values())
    
    print(f"Total processed: {total_processed}")
    print(f"Total errors: {total_errors}")
    print(f"Stats saved to: {stats_path}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())