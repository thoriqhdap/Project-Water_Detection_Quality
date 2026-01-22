#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Classification Trainer
"""

from typing import Dict, List
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm

from .base_trainer import BaseTrainer
from .metrics import ClassificationMetrics


class ClassificationTrainer(BaseTrainer):
    """
    Trainer untuk water quality classification task.
    """
    
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        device: str = "auto",
        scheduler=None,
        config: Dict = None,
        num_classes: int = 4,
        class_names: List[str] = None
    ):
        super().__init__(model, criterion, optimizer, device, scheduler, config)
        
        self.num_classes = num_classes
        self.class_names = class_names or [
            'Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar'
        ]
        self.metrics = ClassificationMetrics(
            num_classes=num_classes,
            class_names=self.class_names
        )
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        self.metrics.reset()
        
        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = len(train_loader)
        
        pbar = tqdm(train_loader, desc="Training", leave=False)
        
        for batch_idx, batch in enumerate(pbar):
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass with AMP
            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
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
                probs = F.softmax(outputs, dim=1)
                preds = outputs.argmax(dim=1)
                self.metrics.update(preds, labels, probs)
                
                correct += (preds == labels).sum().item()
                total += labels.size(0)
            
            total_loss += loss.item() * self.accumulation_steps
            
            # Update progress bar
            pbar.set_postfix({
                'loss': total_loss / (batch_idx + 1),
                'acc': correct / total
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
        correct = 0
        total = 0
        num_batches = len(val_loader)
        
        pbar = tqdm(val_loader, desc="Validation", leave=False)
        
        for batch in pbar:
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            
            with autocast(enabled=self.use_amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
            
            probs = F.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            self.metrics.update(preds, labels, probs)
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()
            
            pbar.set_postfix({
                'loss': total_loss / (pbar.n + 1),
                'acc': correct / total
            })
        
        # Compute epoch metrics
        epoch_metrics = self.metrics.compute()
        epoch_metrics['loss'] = total_loss / num_batches
        
        return epoch_metrics
    
    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Predict water quality.
        
        Args:
            images: Input images (B, 3, H, W)
        
        Returns:
            Dict with 'labels', 'probs', 'confidence'
        """
        self.model.eval()
        images = images.to(self.device)
        
        with autocast(enabled=self.use_amp):
            outputs = self.model(images)
        
        probs = F.softmax(outputs, dim=1)
        confidence, labels = torch.max(probs, dim=1)
        
        return {
            'labels': labels,
            'probs': probs,
            'confidence': confidence,
            'class_names': [self.class_names[l.item()] for l in labels]
        }
    
    def get_confusion_matrix(self):
        """Get confusion matrix from last validation."""
        return self.metrics.get_confusion_matrix()
    
    def get_classification_report(self) -> str:
        """Get classification report from last validation."""
        return self.metrics.get_classification_report()