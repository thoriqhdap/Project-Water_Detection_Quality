#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Run Inference Pipeline

Inference script untuk water quality analysis.
"""

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

from src.inference.pipeline import WaterQualityPipeline
from src.utils.config import load_config


def process_single_image(
    pipeline: WaterQualityPipeline,
    image_path: str,
    output_dir: Path,
    save_visualization: bool = True
) -> dict:
    """Process single image."""
    print(f"\n📷 Processing: {image_path}")
    
    # Run analysis
    result = pipeline.analyze(image_path, generate_visualization=save_visualization)
    
    # Print summary
    print(pipeline.get_summary(result))
    
    # Save results
    if save_visualization and result.get('visualization'):
        image_name = Path(image_path).stem
        
        for viz_name, viz_img in result['visualization'].items():
            viz_path = output_dir / f"{image_name}_{viz_name}.png"
            cv2.imwrite(str(viz_path), cv2.cvtColor(viz_img, cv2.COLOR_RGB2BGR))
    
    # Return simplified result
    return {
        'image': str(image_path),
        'has_water': result['has_water'],
        'water_ratio': result['water_ratio'],
        'classification': result.get('classification'),
    }


def process_directory(
    pipeline: WaterQualityPipeline,
    input_dir: str,
    output_dir: Path,
    save_visualization: bool = True
) -> list:
    """Process all images in directory."""
    input_dir = Path(input_dir)
    
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    images = [f for f in input_dir.iterdir() if f.suffix.lower() in valid_exts]
    
    print(f"\n📁 Found {len(images)} images in {input_dir}")
    
    results = []
    for img_path in images:
        result = process_single_image(
            pipeline, str(img_path), output_dir, save_visualization
        )
        results.append(result)
    
    return results


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Run water quality inference")
    
    parser.add_argument(
        "input",
        type=str,
        help="Input image or directory"
    )
    parser.add_argument(
        "--seg-checkpoint",
        type=str,
        default="checkpoints/segmentation/best_model.pth",
        help="Segmentation checkpoint"
    )
    parser.add_argument(
        "--cls-checkpoint",
        type=str,
        default="checkpoints/classification/best_model.pth",
        help="Classification checkpoint"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="outputs/predictions",
        help="Output directory"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/app/config.yaml",
        help="App config file"
    )
    parser.add_argument(
        "--no-vis",
        action="store_true",
        help="Don't save visualizations"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device"
    )
    parser.add_argument(
        "--tta",
        action="store_true",
        help="Use test-time augmentation"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = {}
    if Path(args.config).exists():
        config = load_config(args.config)
    
    # Setup output
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get model configs
    models_config = config.get("models", {})
    seg_config = models_config.get("segmentation", {})
    cls_config = models_config.get("classification", {})
    
    # Check checkpoints
    seg_checkpoint = args.seg_checkpoint
    cls_checkpoint = args.cls_checkpoint
    
    if not Path(seg_checkpoint).exists():
        print(f"⚠ Segmentation checkpoint not found: {seg_checkpoint}")
        seg_checkpoint = None
    
    if not Path(cls_checkpoint).exists():
        print(f"⚠ Classification checkpoint not found: {cls_checkpoint}")
        cls_checkpoint = None
    
    if seg_checkpoint is None and cls_checkpoint is None:
        print("✗ No checkpoints found. Cannot run inference.")
        return 1
    
    # Create pipeline
    print("\n🔧 Initializing pipeline...")
    
    pipeline = WaterQualityPipeline(
        segmentation_checkpoint=seg_checkpoint,
        classification_checkpoint=cls_checkpoint,
        device=args.device,
        seg_input_size=seg_config.get("input_size", 512),
        seg_threshold=seg_config.get("threshold", 0.5),
        seg_architecture="unet",
        seg_encoder=seg_config.get("encoder", "resnet34"),
        cls_input_size=cls_config.get("input_size", 260),
        cls_backbone=cls_config.get("model_name", "efficientnet_b2"),
        cls_num_classes=cls_config.get("num_classes", 4),
    )
    
    print("✓ Pipeline ready")
    
    # Process input
    input_path = Path(args.input)
    save_viz = not args.no_vis
    
    if input_path.is_file():
        results = [process_single_image(pipeline, str(input_path), output_dir, save_viz)]
    elif input_path.is_dir():
        results = process_directory(pipeline, str(input_path), output_dir, save_viz)
    else:
        print(f"✗ Input not found: {input_path}")
        return 1
    
    # Save results
    results_path = output_dir / "results.json"
    
    # Clean results for JSON
    clean_results = []
    for r in results:
        clean_r = {
            'image': r['image'],
            'has_water': r['has_water'],
            'water_ratio': float(r['water_ratio']),
        }
        if r['classification']:
            clean_r['classification'] = {
                'class': r['classification']['class_name'],
                'confidence': float(r['classification']['confidence']),
            }
        clean_results.append(clean_r)
    
    with open(results_path, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': clean_results
        }, f, indent=2)
    
    print(f"\n✓ Results saved to {results_path}")
    
    # Summary
    print("\n" + "=" * 50)
    print("INFERENCE SUMMARY")
    print("=" * 50)
    print(f"Total images: {len(results)}")
    
    water_detected = sum(1 for r in results if r['has_water'])
    print(f"Water detected: {water_detected}/{len(results)}")
    
    if any(r['classification'] for r in results):
        classes = [r['classification']['class_name'] for r in results if r['classification']]
        from collections import Counter
        class_counts = Counter(classes)
        print("\nClassification distribution:")
        for cls, count in class_counts.items():
            print(f"  {cls}: {count}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())