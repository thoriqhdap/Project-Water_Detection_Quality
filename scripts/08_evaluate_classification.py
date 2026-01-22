#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Evaluate Classification Model

Evaluation dan visualisasi hasil classification model.
"""

import sys
import argparse
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from tqdm import tqdm

from src.models.classification import create_classifier
from src.data.classification_dataset import WaterClassificationDataset
from src.data.transforms import get_classification_transforms
from src.training.metrics import ClassificationMetrics
from src.utils.config import load_config
from src.utils.checkpoint import load_checkpoint
from src.utils.visualization import plot_confusion_matrix


def evaluate(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: str,
    class_names: list
) -> tuple:
    """Evaluate model on dataset."""
    model.eval()
    metrics = ClassificationMetrics(
        num_classes=len(class_names),
        class_names=class_names
    )
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            images = batch['image'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(images)
            metrics.update(outputs, labels)
    
    results = metrics.compute()
    cm = metrics.get_confusion_matrix()
    report = metrics.get_classification_report()
    
    return results, cm, report


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Evaluate classification model")
    
    parser.add_argument(
        "--checkpoint", "-c",
        type=str,
        default="checkpoints/classification/best_model.pth",
        help="Model checkpoint"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/training/classification.yaml",
        help="Config file"
    )
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="outputs/reports",
        help="Output directory"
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
    
    class_names = model_config.get("class_names", [
        'Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar'
    ])
    
    # Create model
    print("\nLoading model...")
    model = create_classifier(
        backbone=model_config.get("name", "efficientnet_b2"),
        num_classes=len(class_names),
        pretrained=False,
        dropout=model_config.get("dropout", 0.3),
    )
    
    # Load checkpoint
    load_checkpoint(args.checkpoint, model=model, device=device)
    model = model.to(device)
    model.eval()
    
    # Create test dataset
    print("\nLoading test dataset...")
    test_transform = get_classification_transforms(
        split="val",
        image_size=data_config.get("image_size", 260)
    )
    
    test_dir = data_config.get("test_dir", data_config.get("val_dir"))
    
    test_dataset = WaterClassificationDataset(
        root_dir=test_dir,
        transform=test_transform,
        class_names=class_names,
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=data_config.get("batch_size", 16),
        shuffle=False,
        num_workers=2,
    )
    
    print(f"Test samples: {len(test_dataset)}")
    print(f"Class distribution: {test_dataset.class_counts}")
    
    # Evaluate
    print("\nEvaluating...")
    results, cm, report = evaluate(model, test_loader, device, class_names)
    
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"\nAccuracy: {results['accuracy']:.4f}")
    print(f"F1 (macro): {results['f1_macro']:.4f}")
    print(f"F1 (weighted): {results['f1_weighted']:.4f}")
    print(f"Precision (macro): {results['precision_macro']:.4f}")
    print(f"Recall (macro): {results['recall_macro']:.4f}")
    
    print("\n" + "-" * 50)
    print("CLASSIFICATION REPORT")
    print("-" * 50)
    print(report)
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    results_path = output_dir / "classification_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {results_path}")
    
    # Save report
    report_path = output_dir / "classification_report.md"
    with open(report_path, 'w') as f:
        f.write("# Classification Report\n\n")
        f.write(f"## Overall Metrics\n\n")
        f.write(f"- Accuracy: {results['accuracy']:.4f}\n")
        f.write(f"- F1 (macro): {results['f1_macro']:.4f}\n")
        f.write(f"- F1 (weighted): {results['f1_weighted']:.4f}\n\n")
        f.write("## Detailed Report\n\n```\n")
        f.write(report)
        f.write("\n```\n")
    print(f"✓ Report saved to {report_path}")
    
    # Plot confusion matrix
    cm_path = output_dir.parent / "visualizations" / "confusion_matrix.png"
    cm_path.parent.mkdir(parents=True, exist_ok=True)
    
    plot_confusion_matrix(
        cm,
        class_names,
        save_path=str(cm_path),
        title="Water Quality Classification - Confusion Matrix"
    )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())