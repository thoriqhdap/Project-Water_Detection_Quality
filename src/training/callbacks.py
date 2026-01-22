#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Training Callbacks
"""

from typing import Dict, Optional, Callable, Any
from pathlib import Path
import json
import torch
import torch.nn as nn


class EarlyStopping:
    """
    Early stopping untuk menghentikan training jika tidak ada improvement.
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = "max",
        verbose: bool = True
    ):
        """
        Args:
            patience: Epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'max' or 'min'
            verbose: Print messages
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == "max":
            self.is_better = lambda score, best: score > best + min_delta
        else:
            self.is_better = lambda score, best: score < best - min_delta
    
    def __call__(self, score: float) -> bool:
        """
        Check if should stop.
        
        Args:
            score: Current metric value
        
        Returns:
            True if should stop training
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            if self.verbose:
                print(f"  ↑ New best: {score:.4f}")
        else:
            self.counter += 1
            if self.verbose:
                print(f"  → No improvement ({self.counter}/{self.patience})")
            
            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"  ✗ Early stopping triggered")
                return True
        
        return False
    
    def reset(self):
        """Reset state."""
        self.counter = 0
        self.best_score = None
        self.early_stop = False


class ModelCheckpoint:
    """
    Save model checkpoints during training.
    """
    
    def __init__(
        self,
        save_dir: str,
        monitor: str = "val_loss",
        mode: str = "min",
        save_best: bool = True,
        save_last: bool = True,
        save_every: Optional[int] = None,
        verbose: bool = True
    ):
        """
        Args:
            save_dir: Directory to save checkpoints
            monitor: Metric to monitor
            mode: 'max' or 'min'
            save_best: Save best model
            save_last: Save last model
            save_every: Save every N epochs
            verbose: Print messages
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.monitor = monitor
        self.mode = mode
        self.save_best = save_best
        self.save_last = save_last
        self.save_every = save_every
        self.verbose = verbose
        
        self.best_score = None
        
        if mode == "max":
            self.is_better = lambda score, best: score > best
        else:
            self.is_better = lambda score, best: score < best
    
    def __call__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        scheduler: Any = None,
        extra_info: Dict = None
    ) -> bool:
        """
        Save checkpoint if needed.
        
        Returns:
            True if saved best model
        """
        saved_best = False
        score = metrics.get(self.monitor)
        
        # Prepare checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
        }
        
        if scheduler is not None:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
        if extra_info is not None:
            checkpoint.update(extra_info)
        
        # Save best
        if self.save_best and score is not None:
            if self.best_score is None or self.is_better(score, self.best_score):
                self.best_score = score
                path = self.save_dir / "best_model.pth"
                torch.save(checkpoint, path)
                saved_best = True
                if self.verbose:
                    print(f"  ✓ Saved best model: {self.monitor}={score:.4f}")
        
        # Save last
        if self.save_last:
            path = self.save_dir / "latest_model.pth"
            torch.save(checkpoint, path)
        
        # Save every N epochs
        if self.save_every and (epoch + 1) % self.save_every == 0:
            path = self.save_dir / f"epoch_{epoch+1}.pth"
            torch.save(checkpoint, path)
            if self.verbose:
                print(f"  ✓ Saved checkpoint: epoch_{epoch+1}.pth")
        
        return saved_best
    
    def load_best(self, model: nn.Module, optimizer: torch.optim.Optimizer = None) -> Dict:
        """Load best checkpoint."""
        path = self.save_dir / "best_model.pth"
        return self._load(path, model, optimizer)
    
    def load_latest(self, model: nn.Module, optimizer: torch.optim.Optimizer = None) -> Dict:
        """Load latest checkpoint."""
        path = self.save_dir / "latest_model.pth"
        return self._load(path, model, optimizer)
    
    def _load(
        self,
        path: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer = None
    ) -> Dict:
        """Load checkpoint from path."""
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        
        checkpoint = torch.load(path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"  ✓ Loaded checkpoint from {path}")
        return checkpoint


class LRSchedulerCallback:
    """
    Learning rate scheduler wrapper.
    """
    
    def __init__(
        self,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        step_on: str = "epoch",  # "epoch" or "batch"
        monitor: Optional[str] = None  # For ReduceLROnPlateau
    ):
        """
        Args:
            scheduler: PyTorch scheduler
            step_on: When to step ('epoch' or 'batch')
            monitor: Metric for ReduceLROnPlateau
        """
        self.scheduler = scheduler
        self.step_on = step_on
        self.monitor = monitor
        self.is_plateau = isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)
    
    def step_batch(self):
        """Step after each batch (for OneCycleLR, etc.)"""
        if self.step_on == "batch" and not self.is_plateau:
            self.scheduler.step()
    
    def step_epoch(self, metrics: Dict[str, float] = None):
        """Step after each epoch."""
        if self.step_on == "epoch":
            if self.is_plateau and self.monitor and metrics:
                score = metrics.get(self.monitor)
                if score is not None:
                    self.scheduler.step(score)
            else:
                self.scheduler.step()
    
    def get_last_lr(self) -> float:
        """Get current learning rate."""
        if hasattr(self.scheduler, 'get_last_lr'):
            return self.scheduler.get_last_lr()[0]
        return self.scheduler.optimizer.param_groups[0]['lr']


class TrainingHistory:
    """
    Track training history.
    """
    
    def __init__(self):
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'lr': [],
        }
    
    def update(self, metrics: Dict[str, float], lr: float = None):
        """Update history with epoch metrics."""
        for key, value in metrics.items():
            if key not in self.history:
                self.history[key] = []
            self.history[key].append(value)
        
        if lr is not None:
            self.history['lr'].append(lr)
    
    def save(self, path: str):
        """Save history to JSON."""
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def load(self, path: str):
        """Load history from JSON."""
        with open(path, 'r') as f:
            self.history = json.load(f)
    
    def get(self, key: str) -> list:
        """Get history for a metric."""
        return self.history.get(key, [])
    
    def get_best(self, key: str, mode: str = "max") -> tuple:
        """Get best value and epoch for a metric."""
        values = self.history.get(key, [])
        if not values:
            return None, None
        
        if mode == "max":
            best_idx = max(range(len(values)), key=lambda i: values[i])
        else:
            best_idx = min(range(len(values)), key=lambda i: values[i])
        
        return values[best_idx], best_idx


# ============================================================================
# TESTING
# ============================================================================

if __name__ == "__main__":
    print("Testing Callbacks...")
    print("=" * 60)
    
    # Test EarlyStopping
    print("\n1. EarlyStopping:")
    early_stop = EarlyStopping(patience=3, mode="max", verbose=True)
    
    scores = [0.5, 0.6, 0.65, 0.64, 0.63, 0.62]
    for i, score in enumerate(scores):
        print(f"   Epoch {i+1}: score={score}")
        if early_stop(score):
            print(f"   → Stopped at epoch {i+1}")
            break
    
    # Test ModelCheckpoint
    print("\n2. ModelCheckpoint:")
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        checkpoint = ModelCheckpoint(
            save_dir=tmpdir,
            monitor="val_iou",
            mode="max",
            save_best=True,
            save_last=True,
            save_every=2,
            verbose=True
        )
        
        # Create dummy model and optimizer
        model = nn.Linear(10, 2)
        optimizer = torch.optim.Adam(model.parameters())
        
        # Simulate training
        for epoch in range(5):
            metrics = {'val_iou': 0.5 + epoch * 0.05, 'val_loss': 0.5 - epoch * 0.05}
            print(f"   Epoch {epoch+1}: val_iou={metrics['val_iou']:.2f}")
            checkpoint(model, optimizer, epoch, metrics)
    
    # Test TrainingHistory
    print("\n3. TrainingHistory:")
    history = TrainingHistory()
    
    for i in range(5):
        history.update({
            'train_loss': 1.0 - i * 0.1,
            'val_loss': 1.1 - i * 0.08,
            'val_iou': 0.5 + i * 0.05,
        }, lr=0.001 * (0.9 ** i))
    
    print(f"   Train loss: {history.get('train_loss')}")
    print(f"   Best val_iou: {history.get_best('val_iou', 'max')}")
    
    print("\n" + "=" * 60)
    print("✓ All callback tests passed!")