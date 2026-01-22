#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Visualization utilities
"""

from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_training_curves(
    history: Dict[str, List[float]],
    metrics: List[str] = None,
    save_path: str = None,
    title: str = "Training Curves",
    figsize: Tuple[int, int] = (12, 4)
):
    """
    Plot training curves.
    
    Args:
        history: Training history dict
        metrics: Metrics to plot (default: loss and main metric)
        save_path: Path to save figure
        title: Figure title
        figsize: Figure size
    """
    if metrics is None:
        # Auto-detect metrics
        metrics = ['loss']
        for key in history.keys():
            if 'iou' in key.lower() or 'f1' in key.lower() or 'accuracy' in key.lower():
                base_metric = key.replace('train_', '').replace('val_', '')
                if base_metric not in metrics:
                    metrics.append(base_metric)
    
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    
    if n_metrics == 1:
        axes = [axes]
    
    for ax, metric in zip(axes, metrics):
        train_key = f'train_{metric}' if f'train_{metric}' in history else metric
        val_key = f'val_{metric}' if f'val_{metric}' in history else None
        
        if train_key in history:
            epochs = range(1, len(history[train_key]) + 1)
            ax.plot(epochs, history[train_key], 'b-', label='Train', linewidth=2)
        
        if val_key and val_key in history:
            epochs = range(1, len(history[val_key]) + 1)
            ax.plot(epochs, history[val_key], 'r-', label='Val', linewidth=2)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'{metric.replace("_", " ").title()}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: str = None,
    title: str = "Confusion Matrix",
    figsize: Tuple[int, int] = (8, 6),
    normalize: bool = True,
    cmap: str = "Blues"
):
    """
    Plot confusion matrix.
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        save_path: Path to save figure
        title: Figure title
        figsize: Figure size
        normalize: Normalize by row
        cmap: Colormap
    """
    if normalize:
        cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)
    else:
        cm_norm = cm
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt='.2f' if normalize else 'd',
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        vmin=0,
        vmax=1 if normalize else None
    )
    
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def visualize_predictions(
    images: List[np.ndarray],
    predictions: List[Dict],
    ground_truth: List = None,
    task: str = "segmentation",
    save_path: str = None,
    figsize: Tuple[int, int] = None,
    max_images: int = 8
):
    """
    Visualize model predictions.
    
    Args:
        images: List of input images
        predictions: List of prediction dicts
        ground_truth: Optional ground truth
        task: 'segmentation' or 'classification'
        save_path: Path to save figure
        figsize: Figure size
        max_images: Maximum images to show
    """
    n_images = min(len(images), max_images)
    
    if task == "segmentation":
        n_cols = 3 if ground_truth else 2
        n_rows = n_images
        figsize = figsize or (4 * n_cols, 3 * n_rows)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(n_images):
            # Original image
            axes[i, 0].imshow(images[i])
            axes[i, 0].set_title('Input')
            axes[i, 0].axis('off')
            
            # Prediction
            if 'mask' in predictions[i]:
                axes[i, 1].imshow(predictions[i]['mask'], cmap='Blues')
            axes[i, 1].set_title(f"Pred (Water: {predictions[i].get('water_ratio', 0):.1%})")
            axes[i, 1].axis('off')
            
            # Ground truth
            if ground_truth:
                axes[i, 2].imshow(ground_truth[i], cmap='Blues')
                axes[i, 2].set_title('Ground Truth')
                axes[i, 2].axis('off')
    
    else:  # classification
        n_cols = min(n_images, 4)
        n_rows = (n_images + n_cols - 1) // n_cols
        figsize = figsize or (4 * n_cols, 4 * n_rows)
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = np.array(axes).flatten()
        
        for i in range(n_images):
            axes[i].imshow(images[i])
            
            pred = predictions[i]
            title = f"{pred.get('class_name', 'N/A')}\n({pred.get('confidence', 0):.1%})"
            
            if ground_truth:
                gt = ground_truth[i] if isinstance(ground_truth[i], str) else f"Class {ground_truth[i]}"
                correct = pred.get('class_name') == gt or pred.get('label') == ground_truth[i]
                color = 'green' if correct else 'red'
                title += f"\nGT: {gt}"
                axes[i].set_title(title, color=color)
            else:
                axes[i].set_title(title)
            
            axes[i, 0].axis('off')
        
        # Hide unused axes
        for i in range(n_images, len(axes)):
            axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


def plot_class_distribution(
    class_counts: Dict[str, int],
    save_path: str = None,
    title: str = "Class Distribution",
    figsize: Tuple[int, int] = (10, 6)
):
    """
    Plot class distribution bar chart.
    
    Args:
        class_counts: Dict of class_name -> count
        save_path: Path to save figure
        title: Figure title
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    
    colors = plt.cm.viridis(np.linspace(0, 0.8, len(classes)))
    
    bars = ax.bar(classes, counts, color=colors, edgecolor='black')
    
    # Add count labels
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            str(count),
            ha='center',
            va='bottom',
            fontsize=10
        )
    
    ax.set_xlabel('Class')
    ax.set_ylabel('Count')
    ax.set_title(title)
    
    # Rotate labels if needed
    if len(classes) > 4:
        plt.xticks(rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved figure to {save_path}")
    
    plt.show()


# Testing
if __name__ == "__main__":
    print("Testing visualization utilities...")
    
    # Test training curves
    history = {
        'train_loss': [0.8, 0.6, 0.4, 0.3, 0.25],
        'val_loss': [0.85, 0.65, 0.45, 0.35, 0.30],
        'train_iou': [0.5, 0.6, 0.7, 0.75, 0.80],
        'val_iou': [0.45, 0.55, 0.65, 0.70, 0.75],
    }
    
    print("1. Training curves:")
    plot_training_curves(history, metrics=['loss', 'iou'])
    
    # Test confusion matrix
    print("\n2. Confusion matrix:")
    cm = np.array([
        [45, 3, 2, 0],
        [5, 40, 3, 2],
        [1, 4, 38, 7],
        [0, 1, 5, 44]
    ])
    class_names = ['Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar']
    plot_confusion_matrix(cm, class_names)
    
    # Test class distribution
    print("\n3. Class distribution:")
    class_counts = {
        'Bersih': 500,
        'Sedikit_Kotor': 350,
        'Kotor': 200,
        'Sangat_Tercemar': 150
    }
    plot_class_distribution(class_counts)
    
    print("\n✓ Visualization tests passed!")