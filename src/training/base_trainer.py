#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Base Trainer Class
"""

from typing import Dict, Optional, Any, Callable
from pathlib import Path
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from .callbacks import EarlyStopping, ModelCheckpoint, TrainingHistory


class BaseTrainer:
    """
    Base trainer class dengan common functionality.
    
    Features:
    - Mixed precision training (AMP)
    - Gradient accumulation
    - Gradient clipping
    - Learning rate scheduling
    - Early stopping
    - Model checkpointing
    - Training history
    """
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str = "auto",
        scheduler: Any = None,
        config: Dict = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model
            criterion: Loss function
            optimizer: Optimizer
            device: 'cuda', 'cpu', or 'auto'
            scheduler: Learning rate scheduler
            config: Training configuration dict
        """
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # Model and training components
        self.model = model.to(self.device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        
        # Config
        self.config = config or {}
        
        # Training settings
        self.use_amp = self.config.get('use_amp', True) and self.device.type == 'cuda'
        self.grad_clip = self.config.get('grad_clip', None)
        self.accumulation_steps = self.config.get('accumulation_steps', 1)
        
        # AMP scaler
        self.scaler = GradScaler() if self.use_amp else None
        
        # Callbacks
        self.early_stopping = None
        self.checkpoint = None
        self.history = TrainingHistory()
        
        # State
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = None
    
    def setup_callbacks(
        self,
        checkpoint_dir: str,
        monitor: str = "val_loss",
        mode: str = "min",
        patience: int = 10,
        save_every: int = 5
    ):
        """Setup training callbacks."""
        self.checkpoint = ModelCheckpoint(
            save_dir=checkpoint_dir,
            monitor=monitor,
            mode=mode,
            save_best=True,
            save_last=True,
            save_every=save_every
        )
        
        self.early_stopping = EarlyStopping(
            patience=patience,
            mode=mode,
            verbose=True
        )
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch. Override in subclass.
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Dict of training metrics
        """
        raise NotImplementedError
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """
        Validate model. Override in subclass.
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Dict of validation metrics
        """
        raise NotImplementedError
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        start_epoch: int = 0
    ) -> Dict[str, list]:
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs
            start_epoch: Starting epoch (for resume)
        
        Returns:
            Training history
        """
        print("\n" + "=" * 60)
        print("STARTING TRAINING")
        print("=" * 60)
        print(f"Epochs: {epochs}")
        print(f"Training samples: {len(train_loader.dataset)}")
        print(f"Validation samples: {len(val_loader.dataset)}")
        print(f"Batch size: {train_loader.batch_size}")
        print(f"AMP: {self.use_amp}")
        print(f"Accumulation steps: {self.accumulation_steps}")
        print("=" * 60 + "\n")
        
        start_time = time.time()
        
        for epoch in range(start_epoch, epochs):
            self.current_epoch = epoch
            epoch_start = time.time()
            
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 40)
            
            # Train
            train_metrics = self.train_epoch(train_loader)
            
            # Validate
            val_metrics = self.validate(val_loader)
            
            # Combine metrics
            metrics = {f"train_{k}": v for k, v in train_metrics.items()}
            metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
            
            # Get current LR
            current_lr = self.optimizer.param_groups[0]['lr']
            metrics['lr'] = current_lr
            
            # Update history
            self.history.update(metrics, lr=current_lr)
            
            # Print metrics
            epoch_time = time.time() - epoch_start
            self._print_metrics(metrics, epoch_time)
            
            # Checkpoint
            if self.checkpoint:
                self.checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    metrics,
                    scheduler=self.scheduler,
                    extra_info={'config': self.config}
                )
            
            # Early stopping
            if self.early_stopping:
                monitor_value = metrics.get(self.checkpoint.monitor if self.checkpoint else 'val_loss')
                if monitor_value is not None and self.early_stopping(monitor_value):
                    print(f"\nEarly stopping at epoch {epoch + 1}")
                    break
            
            # Step scheduler
            if self.scheduler:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(metrics.get('val_loss', 0))
                else:
                    self.scheduler.step()
        
        total_time = time.time() - start_time
        print("\n" + "=" * 60)
        print(f"TRAINING COMPLETED in {total_time / 60:.1f} minutes")
        print("=" * 60)
        
        return self.history.history
    
    def _print_metrics(self, metrics: Dict[str, float], epoch_time: float):
        """Print epoch metrics."""
        # Training metrics
        train_str = " | ".join([
            f"{k.replace('train_', '')}: {v:.4f}"
            for k, v in metrics.items()
            if k.startswith('train_')
        ])
        print(f"  Train: {train_str}")
        
        # Validation metrics
        val_str = " | ".join([
            f"{k.replace('val_', '')}: {v:.4f}"
            for k, v in metrics.items()
            if k.startswith('val_')
        ])
        print(f"  Val:   {val_str}")
        
        # LR and time
        print(f"  LR: {metrics.get('lr', 0):.6f} | Time: {epoch_time:.1f}s")
    
    def save_history(self, path: str):
        """Save training history."""
        self.history.save(path)
    
    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        print(f"Loaded checkpoint from epoch {self.current_epoch + 1}")
        
        return checkpoint