#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate Segmentation Model

Evaluation dan visualisasi hasil segmentation model.
"""

import sys
import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
import cv2
from tqdm import tqdm

from src.models.segmentation import WaterSegmentationModel
from src.data.segmentation_dataset import WaterSegmentationDataset
from src.data.transforms import get_segmentation_transforms
from src.training.metrics import SegmentationMetrics
from src.utils.config import load_config
from src.utils.checkpoint import load_checkpoint


def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    threshold: float = 0.5
) -> dict:
    """Evaluate model on dataset."""
    model.eval()
    metrics = SegmentationMetrics(threshold=threshold)
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            
            outputs = model(images)
            metrics.update(outputs, masks)
    
    return metrics.compute()


def visualize_predictions(
    model: torch.nn.Module,
    dataset: WaterSegmentationDataset,
    output_dir: Path,
    device: str,
    num_samples: int = 10,
    threshold: float = 0.5
):
    """Visualize predictions."""
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    indices = np.random.choice(len(dataset), min(num_samples, len(dataset)), replace=False)
    
    for idx in tqdm(indices, desc="Visualizing"):
        # Get raw image and mask
        image_raw, mask_raw = dataset.get_sample(idx)
        
        # Get model prediction
        sample = dataset[idx]
        image_tensor = sample['image'].unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(image_tensor)
            prob = torch.sigmoid(output)
            pred_mask = (prob > threshold).float()
        
        pred_mask_np = pred_mask.squeeze().cpu().numpy()
        
        # Resize prediction to original size
        pred_mask_resized = cv2.resize(
            pred_mask_np,
            (image_raw.shape[1], image_raw.shape[0]),
            interpolation=cv2.INTER_NEAREST
        )
        
        # Create visualization
        # Original image
        img_rgb = cv2.cvtColor(image_raw, cv2.COLOR_RGB2BGR)
        
        # Ground truth overlay
        gt_overlay = img_rgb.copy()
        gt_mask_bool = mask_raw > 127
        gt_overlay[gt_mask_bool] = gt_overlay[gt_mask_bool] * 0.5 + np.array([0, 255, 0]) * 0.5
        
        # Prediction overlay
        pred_overlay = img_rgb.copy()
        pred_mask_bool = pred_mask_resized > 0.5
        pred_overlay[pred_mask_bool] = pred_overlay[pred_mask_bool] * 0.5 + np.array([255, 0, 0]) * 0.5
        
        # Combine
        combined = np.hstack([img_rgb, gt_overlay, pred_overlay])
        
        # Save
        filename = sample['filename'].replace('.', '_') + '_pred.png'
        cv2.imwrite(str(output_dir / filename), combined)
    
    print(f"✓ Saved {len(indices)} visualizations to {output_dir}")


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Evaluate segmentation model")
    
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default="checkpoints/segmentation/best_model.pth",
        help="Model checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training/segmentation.yaml",
        help="Config file"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="outputs/visualizations/segmentation_samples",
        help="Output directory"
    )
    parser.add_argument(
        "--num-vis",
        type=int,
        default=20,
        help="Number of visualizations"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device"
    )
    
    args = parser.parse_args()
    
    # Device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Device: {device}")
    
    # Load config
    config = load_config(args.config)
    model_config = config.get("model", {})
    data_config = config.get("data", {})
    
    # Create model
    print("\nLoading model...")
    model = WaterSegmentationModel(
        architecture=model_config.get("name", "unet"),
        encoder_name=model_config.get("encoder_name", "resnet34"),
        encoder_weights=None,
        num_classes=model_config.get("num_classes", 1),
    )
    
    # Load checkpoint
    load_checkpoint(args.checkpoint, model=model, device=device)
    model = model.to(device)
    model.eval()
    
    # Create test dataset
    print("\nLoading test dataset...")
    test_transform = get_segmentation_transforms(
        split="val",
        image_size=data_config.get("image_size", 512)
    )
    
    test_dataset = WaterSegmentationDataset(
        images_dir=data_config.get("val_images_dir", "data/processed/segmentation/val/images"),
        masks_dir=data_config.get("val_masks_dir", "data/processed/segmentation/val/masks"),
        transform=test_transform,
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=data_config.get("batch_size", 4),
        shuffle=False,
        num_workers=2,
    )
    
    print(f"Test samples: {len(test_dataset)}")
    
    # Evaluate
    print("\nEvaluating...")
    results = evaluate(model, test_loader, device)
    
    print("\n" + "=" * 40)
    print("EVALUATION RESULTS")
    print("=" * 40)
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir.parent / "segmentation_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {results_path}")
    
    # Visualize
    print("\nGenerating visualizations...")
    visualize_predictions(
        model,
        test_dataset,
        output_dir,
        device,
        num_samples=args.num_vis
    )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())