#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Checkpoint utilities
"""

from typing import Dict, Optional, Any
from pathlib import Path
import torch
import torch.nn as nn
from datetime import datetime


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    save_path: str,
    scheduler: Any = None,
    config: Dict = None,
    extra_info: Dict = None
):
    """
    Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        metrics: Training metrics
        save_path: Path to save checkpoint
        scheduler: Learning rate scheduler
        config: Training configuration
        extra_info: Additional info to save
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'timestamp': datetime.now().isoformat(),
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    if config is not None:
        checkpoint['config'] = config
    
    if extra_info is not None:
        checkpoint.update(extra_info)
    
    torch.save(checkpoint, save_path)
    
    return save_path


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module = None,
    optimizer: torch.optim.Optimizer = None,
    scheduler: Any = None,
    device: str = "cpu",
    strict: bool = True
) -> Dict:
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint
        model: Model to load weights into
        optimizer: Optimizer to load state into
        scheduler: Scheduler to load state into
        device: Device to load to
        strict: Strict loading for model weights
    
    Returns:
        Checkpoint dict
    """
    checkpoint_path = Path(checkpoint_path)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if model is not None and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"✓ Loaded checkpoint from {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    
    if 'metrics' in checkpoint:
        metrics = checkpoint['metrics']
        metrics_str = ", ".join([f"{k}: {v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))])
        print(f"  Metrics: {metrics_str}")
    
    return checkpoint


def load_model_weights(
    model: nn.Module,
    checkpoint_path: str,
    device: str = "cpu",
    strict: bool = True
) -> nn.Module:
    """
    Load only model weights from checkpoint.
    
    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint
        device: Device to load to
        strict: Strict loading
    
    Returns:
        Model with loaded weights
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        # Assume checkpoint is the state dict itself
        state_dict = checkpoint
    
    model.load_state_dict(state_dict, strict=strict)
    
    return model


def get_checkpoint_info(checkpoint_path: str) -> Dict:
    """
    Get information from checkpoint without loading full model.
    
    Args:
        checkpoint_path: Path to checkpoint
    
    Returns:
        Dict with checkpoint information
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    info = {
        'epoch': checkpoint.get('epoch', 'N/A'),
        'timestamp': checkpoint.get('timestamp', 'N/A'),
        'metrics': checkpoint.get('metrics', {}),
        'config': checkpoint.get('config', {}),
    }
    
    # Model info
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        info['model_params'] = sum(p.numel() for p in state_dict.values())
        info['model_keys'] = len(state_dict)
    
    return info


def find_best_checkpoint(
    checkpoint_dir: str,
    monitor: str = "val_iou",
    mode: str = "max"
) -> Optional[Path]:
    """
    Find best checkpoint in directory based on metric.
    
    Args:
        checkpoint_dir: Directory with checkpoints
        monitor: Metric to compare
        mode: 'max' or 'min'
    
    Returns:
        Path to best checkpoint or None
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        return None
    
    best_path = None
    best_value = None
    
    compare = max if mode == "max" else min
    
    for ckpt_path in checkpoint_dir.glob("*.pth"):
        try:
            info = get_checkpoint_info(str(ckpt_path))
            value = info['metrics'].get(monitor)
            
            if value is not None:
                if best_value is None or compare(value, best_value) == value:
                    best_value = value
                    best_path = ckpt_path
        except Exception:
            continue
    
    return best_path


# Testing
if __name__ == "__main__":
    print("Testing checkpoint utilities...")
    
    import tempfile
    
    # Create dummy model and optimizer
    model = nn.Linear(10, 2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Save checkpoint
        save_path = Path(tmpdir) / "checkpoint.pth"
        
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=10,
            metrics={'val_iou': 0.85, 'val_loss': 0.15},
            save_path=str(save_path),
            config={'lr': 0.001}
        )
        
        print(f"Saved checkpoint to {save_path}")
        
        # Get info
        info = get_checkpoint_info(str(save_path))
        print(f"Checkpoint info: {info}")
        
        # Load checkpoint
        new_model = nn.Linear(10, 2)
        new_optimizer = torch.optim.Adam(new_model.parameters())
        
        checkpoint = load_checkpoint(
            str(save_path),
            model=new_model,
            optimizer=new_optimizer
        )
    
    print("\n✓ Checkpoint tests passed!")