#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Segmentation Trainer
"""

from typing import Dict
import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm

from .base_trainer import BaseTrainer
from .metrics import SegmentationMetrics


class SegmentationTrainer(BaseTrainer):
    """
    Trainer untuk water segmentation task.
    """
    
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        device: str = "auto",
        scheduler=None,
        config: Dict = None,
        threshold: float = 0.5
    ):
        super().__init__(model, criterion, optimizer, device, scheduler, config)
        
        self.threshold = threshold
        self.metrics = SegmentationMetrics(threshold=threshold)
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.metrics.reset()
        
        total_loss = 0.0
        num_batches = len(train_loader)
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            # Forward pass with AMP
            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                loss = loss / self.accumulation_steps
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Optimizer step (with accumulation)
            if (batch_idx + 1) % self.accumulation_steps == 0:
                if self.use_amp:
                    if self.grad_clip:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.grad_clip:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip
                        )
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                self.global_step += 1
            
            # Update metrics
            with torch.no_grad():
                self.metrics.update(outputs, masks)
            
            total_loss += loss.item() * self.accumulation_steps
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss / (batch_idx + 1),
                'iou': self.metrics.metrics['iou'].compute()
            })
        
        # Compute epoch metrics
        epoch_metrics = self.metrics.compute()
        epoch_metrics['loss'] = total_loss / num_batches
        
        return epoch_metrics
    
    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate model."""
        self.model.eval()
        self.metrics.reset()
        
        total_loss = 0.0
        num_batches = len(val_loader)
        
        pbar = tqdm(val_loader, desc="Validation", leave=False)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            masks = batch['mask'].to(self.device)
            
            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
            
            self.metrics.update(outputs, masks)
            total_loss += loss.item()
            
            pbar.set_postfix({
                'loss': total_loss / (pbar.n + 1),
                'iou': self.metrics.metrics['iou'].compute()
            })
        
        # Compute epoch metrics
        epoch_metrics = self.metrics.compute()
        epoch_metrics['loss'] = total_loss / num_batches
        
        return epoch_metrics
    
    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """
        Predict segmentation masks.
        
        Args:
            images: Input images (B, 3, H, W)
        
        Returns:
            Binary masks (B, 1, H, W)
        """
        self.model.eval()
        images = images.to(self.device)
        
        with autocast(enabled=self.use_amp):
            outputs = self.model(images)
        
        probs = torch.sigmoid(outputs)
        masks = (probs > self.threshold).float()
        
        return masks