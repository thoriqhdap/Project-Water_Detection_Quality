#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Notebook Utility Functions

Helper functions untuk Jupyter notebooks.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import List, Dict, Optional, Tuple
from IPython.display import display, HTML
import warnings

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Suppress warnings
warnings.filterwarnings('ignore')


def setup_notebook():
    """Setup notebook environment."""
    # Set matplotlib style
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12
    
    # Print project info
    print(f"Project Root: {PROJECT_ROOT}")
    print(f"Python Path configured ✓")
    
    return PROJECT_ROOT


def show_images_grid(
    images: List[np.ndarray],
    titles: List[str] = None,
    cols: int = 4,
    figsize: Tuple[int, int] = None,
    cmap: str = None
):
    """Display images in a grid."""
    n = len(images)
    rows = (n + cols - 1) // cols
    
    if figsize is None:
        figsize = (4 * cols, 4 * rows)
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes = np.atleast_2d(axes)
    
    for idx, (ax, img) in enumerate(zip(axes.flat, images)):
        if len(img.shape) == 2:
            ax.imshow(img, cmap=cmap or 'gray')
        else:
            ax.imshow(img)
        
        if titles and idx < len(titles):
            ax.set_title(titles[idx])
        ax.axis('off')
    
    # Hide empty subplots
    for idx in range(n, rows * cols):
        axes.flat[idx].axis('off')
    
    plt.tight_layout()
    plt.show()


def show_segmentation_result(
    image: np.ndarray,
    mask: np.ndarray,
    prediction: np.ndarray = None,
    figsize: Tuple[int, int] = (15, 5)
):
    """Display segmentation result with overlay."""
    n_plots = 3 if prediction is not None else 2
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Ground truth mask
    axes[1].imshow(mask, cmap='gray')
    axes[1].set_title('Ground Truth Mask')
    axes[1].axis('off')
    
    if prediction is not None:
        # Prediction overlay
        overlay = image.copy()
        pred_bool = prediction > 0.5
        overlay[pred_bool] = overlay[pred_bool] * 0.5 + np.array([255, 0, 0]) * 0.5
        
        axes[2].imshow(overlay.astype(np.uint8))
        axes[2].set_title('Prediction Overlay')
        axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()


def show_classification_result(
    image: np.ndarray,
    class_name: str,
    probabilities: Dict[str, float],
    class_colors: Dict[str, str] = None
):
    """Display classification result with probability bars."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Image
    axes[0].imshow(image)
    axes[0].set_title(f'Predicted: {class_name}', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Probability bars
    classes = list(probabilities.keys())
    probs = [probabilities[c] * 100 for c in classes]
    
    if class_colors:
        colors = [class_colors.get(c, '#1f77b4') for c in classes]
    else:
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(classes)))
    
    bars = axes[1].barh(classes, probs, color=colors)
    axes[1].set_xlabel('Probability (%)')
    axes[1].set_xlim(0, 100)
    axes[1].set_title('Class Probabilities')
    
    # Add percentage labels
    for bar, prob in zip(bars, probs):
        axes[1].text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                     f'{prob:.1f}%', va='center')
    
    plt.tight_layout()
    plt.show()


def plot_training_history(
    history: Dict,
    metrics: List[str] = None,
    figsize: Tuple[int, int] = (14, 5)
):
    """Plot training history curves."""
    if metrics is None:
        metrics = ['loss', 'accuracy']
    
    n_metrics = len(metrics)
    fig, axes = plt.subplots(1, n_metrics, figsize=figsize)
    
    if n_metrics == 1:
        axes = [axes]
    
    for ax, metric in zip(axes, metrics):
        train_key = f'train_{metric}'
        val_key = f'val_{metric}'
        
        if train_key in history:
            ax.plot(history[train_key], label=f'Train {metric.title()}')
        if val_key in history:
            ax.plot(history[val_key], label=f'Val {metric.title()}')
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel(metric.title())
        ax.set_title(f'{metric.title()} over Epochs')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def create_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: List[str],
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = 'Blues'
):
    """Create confusion matrix visualization."""
    fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='True Label',
        xlabel='Predicted Label',
        title='Confusion Matrix'
    )
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black')
    
    plt.tight_layout()
    plt.show()


def get_dataset_stats(data_dir: Path) -> Dict:
    """Get dataset statistics."""
    stats = {
        'total_images': 0,
        'classes': {},
        'extensions': {},
    }
    
    data_path = Path(data_dir)
    
    if not data_path.exists():
        return stats
    
    valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    
    for item in data_path.rglob('*'):
        if item.is_file() and item.suffix.lower() in valid_exts:
            stats['total_images'] += 1
            
            # Count by extension
            ext = item.suffix.lower()
            stats['extensions'][ext] = stats['extensions'].get(ext, 0) + 1
            
            # Count by class (parent directory)
            class_name = item.parent.name
            stats['classes'][class_name] = stats['classes'].get(class_name, 0) + 1
    
    return stats


def print_dataset_summary(stats: Dict):
    """Print dataset summary."""
    print("=" * 50)
    print("DATASET SUMMARY")
    print("=" * 50)
    print(f"Total Images: {stats['total_images']}")
    
    if stats['classes']:
        print("\nClass Distribution:")
        for cls, count in sorted(stats['classes'].items()):
            pct = count / stats['total_images'] * 100
            print(f"  {cls}: {count} ({pct:.1f}%)")
    
    if stats['extensions']:
        print("\nFile Extensions:")
        for ext, count in stats['extensions'].items():
            print(f"  {ext}: {count}")
    
    print("=" * 50)