#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate Masked Dataset for Classification

Script untuk menghasilkan masked dataset menggunakan trained segmentation model.

Usage:
    python scripts/06_generate_masked_dataset.py
    python scripts/06_generate_masked_dataset.py --seg-checkpoint checkpoints/segmentation/best_model.pth
"""

import os
import sys
import argparse
import json
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np
import torch
from tqdm import tqdm
from PIL import Image

from src.models.segmentation import WaterSegmentationModel
from src.data.transforms import get_segmentation_transforms
from src.utils.config import load_config
from src.utils.checkpoint import load_checkpoint


class MaskedDatasetGenerator:
    """Generate masked dataset using segmentation model."""
    
    def __init__(
        self,
        segmentation_checkpoint: str,
        device: str = "auto",
        seg_architecture: str = "unet",
        seg_encoder: str = "resnet34",
        seg_input_size: int = 512,
        threshold: float = 0.5,
        min_water_ratio: float = 0.05,
        mask_background: str = "black",
        apply_morphology: bool = True,
        morphology_kernel_size: int = 5,
    ):
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"Using device: {self.device}")
        
        self.seg_input_size = seg_input_size
        self.threshold = threshold
        self.min_water_ratio = min_water_ratio
        self.mask_background = mask_background
        self.apply_morphology = apply_morphology
        self.morphology_kernel_size = morphology_kernel_size
        
        self.seg_model = self._load_segmentation_model(
            segmentation_checkpoint, seg_architecture, seg_encoder
        )
        
        self.seg_transform = get_segmentation_transforms(
            split="val", image_size=seg_input_size
        )
        
        self.stats = defaultdict(int)
    
    def _load_segmentation_model(
        self, checkpoint_path: str, architecture: str, encoder: str
    ) -> torch.nn.Module:
        print(f"\nLoading segmentation model from {checkpoint_path}...")
        
        model = WaterSegmentationModel(
            architecture=architecture,
            encoder_name=encoder,
            encoder_weights=None,
            num_classes=1,
        )
        
        load_checkpoint(checkpoint_path, model=model, device=self.device)
        model = model.to(self.device)
        model.eval()
        
        print("✓ Segmentation model loaded")
        return model
    
    def generate_mask(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        original_size = (image.shape[1], image.shape[0])
        
        if self.seg_transform:
            transformed = self.seg_transform(image=image, mask=np.zeros_like(image[:, :, 0]))
            image_tensor = transformed['image']
        else:
            image_resized = cv2.resize(image, (self.seg_input_size, self.seg_input_size))
            image_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
        
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.seg_model(image_tensor)
            prob = torch.sigmoid(output)
            pred_mask = (prob > self.threshold).float()
        
        mask = pred_mask.squeeze().cpu().numpy()
        
        mask_resized = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
        
        if self.apply_morphology:
            mask_resized = self._apply_morphology(mask_resized)
        
        mask_uint8 = (mask_resized * 255).astype(np.uint8)
        water_ratio = np.mean(mask_resized)
        
        return mask_uint8, water_ratio
    
    def _apply_morphology(self, mask: np.ndarray) -> np.ndarray:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.morphology_kernel_size, self.morphology_kernel_size)
        )
        mask_uint8 = (mask * 255).astype(np.uint8)
        mask_closed = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
        mask_opened = cv2.morphologyEx(mask_closed, cv2.MORPH_OPEN, kernel)
        return mask_opened.astype(np.float32) / 255.0
    
    def apply_mask(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        mask_float = mask.astype(np.float32) / 255.0
        mask_3ch = np.stack([mask_float] * 3, axis=-1)
        
        if self.mask_background == "black":
            masked = (image * mask_3ch).astype(np.uint8)
        elif self.mask_background == "blur":
            blurred = cv2.GaussianBlur(image, (51, 51), 0)
            masked = (image * mask_3ch + blurred * (1 - mask_3ch)).astype(np.uint8)
        elif self.mask_background == "mean":
            mean_color = np.mean(image, axis=(0, 1), keepdims=True)
            background = np.full_like(image, mean_color)
            masked = (image * mask_3ch + background * (1 - mask_3ch)).astype(np.uint8)
        else:
            masked = (image * mask_3ch).astype(np.uint8)
        
        return masked
    
    def process_image(
        self, image_path: Path, output_dir: Path,
        save_mask: bool = True, save_visualization: bool = False
    ) -> Optional[Dict]:
        image = cv2.imread(str(image_path))
        if image is None:
            self.stats['read_errors'] += 1
            return None
        
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask, water_ratio = self.generate_mask(image_rgb)
        
        if water_ratio < self.min_water_ratio:
            self.stats['skipped_low_water'] += 1
            return None
        
        masked_image = self.apply_mask(image_rgb, mask)
        
        stem = image_path.stem
        suffix = image_path.suffix
        
        masked_path = output_dir / "images" / f"{stem}_masked{suffix}"
        mask_path = output_dir / "masks" / f"{stem}_mask.png"
        
        masked_path.parent.mkdir(parents=True, exist_ok=True)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        
        masked_bgr = cv2.cvtColor(masked_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(masked_path), masked_bgr)
        
        if save_mask:
            cv2.imwrite(str(mask_path), mask)
        
        if save_visualization:
            viz_dir = output_dir / "visualizations"
            viz_dir.mkdir(parents=True, exist_ok=True)
            viz = np.hstack([image_rgb, np.stack([mask, mask, mask], axis=-1), masked_image])
            viz_path = viz_dir / f"{stem}_viz.jpg"
            cv2.imwrite(str(viz_path), cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))
        
        self.stats['processed'] += 1
        
        return {
            'original': str(image_path),
            'masked': str(masked_path),
            'mask': str(mask_path) if save_mask else None,
            'water_ratio': float(water_ratio),
        }
    
    def process_directory(
        self, input_dir: Path, output_dir: Path,
        class_name: Optional[str] = None,
        save_masks: bool = True, save_visualizations: bool = False,
    ) -> List[Dict]:
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        images = [f for f in input_dir.iterdir() if f.suffix.lower() in valid_extensions]
        
        if not images:
            print(f"  No images found in {input_dir}")
            return []
        
        print(f"  Found {len(images)} images")
        
        if class_name:
            class_output_dir = output_dir / class_name
        else:
            class_output_dir = output_dir
        
        results = []
        for img_path in tqdm(images, desc=f"  Processing {class_name or 'images'}"):
            result = self.process_image(
                img_path, class_output_dir,
                save_mask=save_masks, save_visualization=save_visualizations
            )
            if result:
                if class_name:
                    result['class'] = class_name
                results.append(result)
        
        return results
    
    def process_classification_dataset(
        self, input_dir: Path, output_dir: Path,
        save_masks: bool = True, save_visualizations: bool = False,
    ) -> Dict:
        print(f"\n{'=' * 60}")
        print("GENERATING MASKED DATASET")
        print(f"{'=' * 60}")
        print(f"Input: {input_dir}")
        print(f"Output: {output_dir}")
        
        class_dirs = [d for d in input_dir.iterdir() if d.is_dir()]
        
        if not class_dirs:
            print("\nNo class subdirectories found, processing as single directory")
            results = self.process_directory(
                input_dir, output_dir,
                save_masks=save_masks, save_visualizations=save_visualizations
            )
            all_results = results
            class_counts = {}
        else:
            print(f"\nFound {len(class_dirs)} classes")
            all_results = []
            class_counts = {}
            
            for class_dir in class_dirs:
                class_name = class_dir.name
                print(f"\n📁 Processing class: {class_name}")
                
                results = self.process_directory(
                    class_dir, output_dir, class_name=class_name,
                    save_masks=save_masks, save_visualizations=save_visualizations
                )
                
                all_results.extend(results)
                class_counts[class_name] = len(results)
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'config': {
                'threshold': self.threshold,
                'min_water_ratio': self.min_water_ratio,
                'mask_background': self.mask_background,
            },
            'statistics': dict(self.stats),
            'total_processed': len(all_results),
            'class_counts': class_counts,
            'results': all_results,
        }
        
        summary_path = output_dir / "generation_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n{'=' * 60}")
        print("GENERATION SUMMARY")
        print(f"{'=' * 60}")
        print(f"Total processed: {len(all_results)}")
        print(f"Skipped (low water): {self.stats['skipped_low_water']}")
        print(f"✓ Summary saved to {summary_path}")
        
        return summary


def create_dataset_splits(
    input_dir: Path, output_dir: Path,
    train_ratio: float = 0.7, val_ratio: float = 0.15, test_ratio: float = 0.15,
    seed: int = 42, copy_files: bool = True,
) -> Dict:
    np.random.seed(seed)
    
    print(f"\n{'=' * 60}")
    print("CREATING DATASET SPLITS")
    print(f"{'=' * 60}")
    
    images_dir = input_dir / "images" if (input_dir / "images").exists() else input_dir
    class_dirs = [d for d in images_dir.iterdir() if d.is_dir()]
    
    split_info = {'train': [], 'val': [], 'test': []}
    
    if class_dirs:
        for class_dir in class_dirs:
            class_name = class_dir.name
            images_subdir = class_dir / "images" if (class_dir / "images").exists() else class_dir
            images = list(images_subdir.glob("*_masked.*"))
            
            if not images:
                images = [f for f in images_subdir.iterdir() 
                         if f.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
            
            if not images:
                continue
            
            np.random.shuffle(images)
            n = len(images)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            
            train_images = images[:n_train]
            val_images = images[n_train:n_train + n_val]
            test_images = images[n_train + n_val:]
            
            print(f"  {class_name}: {len(train_images)}/{len(val_images)}/{len(test_images)}")
            
            for split, split_images in [('train', train_images), ('val', val_images), ('test', test_images)]:
                split_class_dir = output_dir / split / class_name
                split_class_dir.mkdir(parents=True, exist_ok=True)
                
                for img_path in split_images:
                    dst = split_class_dir / img_path.name
                    if copy_files:
                        shutil.copy2(img_path, dst)
                    else:
                        if dst.exists():
                            dst.unlink()
                        dst.symlink_to(img_path.absolute())
                    split_info[split].append({'path': str(dst), 'class': class_name})
    
    split_summary = {
        'timestamp': datetime.now().isoformat(),
        'counts': {k: len(v) for k, v in split_info.items()},
    }
    
    summary_path = output_dir / "split_info.json"
    with open(summary_path, 'w') as f:
        json.dump(split_summary, f, indent=2)
    
    print(f"✓ Splits created: Train={len(split_info['train'])}, Val={len(split_info['val'])}, Test={len(split_info['test'])}")
    
    return split_summary


def main():
    parser = argparse.ArgumentParser(description="Generate masked dataset")
    
    parser.add_argument("--input-dir", "-i", type=str, default="data/processed/classification/original")
    parser.add_argument("--output-dir", "-o", type=str, default="data/processed/classification/masked")
    parser.add_argument("--seg-checkpoint", type=str, default="checkpoints/segmentation/best_model.pth")
    parser.add_argument("--seg-config", type=str, default="configs/training/segmentation.yaml")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-water-ratio", type=float, default=0.05)
    parser.add_argument("--background", type=str, choices=["black", "blur", "mean"], default="black")
    parser.add_argument("--no-morphology", action="store_true")
    parser.add_argument("--save-masks", action="store_true", default=True)
    parser.add_argument("--save-viz", action="store_true")
    parser.add_argument("--create-splits", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--device", type=str, default="auto")
    
    args = parser.parse_args()
    
    seg_checkpoint = Path(args.seg_checkpoint)
    if not seg_checkpoint.exists():
        print(f"✗ Segmentation checkpoint not found: {seg_checkpoint}")
        print("\nPlease train the segmentation model first:")
        print("  python scripts/04_train_segmentation.py")
        return 1
    
    seg_config = {}
    if Path(args.seg_config).exists():
        seg_config = load_config(args.seg_config)
    
    model_config = seg_config.get("model", {})
    
    generator = MaskedDatasetGenerator(
        segmentation_checkpoint=str(seg_checkpoint),
        device=args.device,
        seg_architecture=model_config.get("name", "unet"),
        seg_encoder=model_config.get("encoder_name", "resnet34"),
        seg_input_size=model_config.get("input_size", 512),
        threshold=args.threshold,
        min_water_ratio=args.min_water_ratio,
        mask_background=args.background,
        apply_morphology=not args.no_morphology,
    )
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists():
        print(f"✗ Input directory not found: {input_dir}")
        return 1
    
    generator.process_classification_dataset(
        input_dir=input_dir, output_dir=output_dir,
        save_masks=args.save_masks, save_visualizations=args.save_viz,
    )
    
    if args.create_splits:
        test_ratio = 1.0 - args.train_ratio - args.val_ratio
        splits_dir = output_dir.parent / "splits"
        create_dataset_splits(
            input_dir=output_dir, output_dir=splits_dir,
            train_ratio=args.train_ratio, val_ratio=args.val_ratio, test_ratio=test_ratio,
        )
    
    print(f"\n✓ Masked dataset generation complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())