#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Logging utilities
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


def setup_logger(
    name: str = "water_quality",
    log_dir: str = None,
    level: int = logging.INFO,
    log_to_file: bool = True,
    log_to_console: bool = True
) -> logging.Logger:
    """
    Setup logger with file and console handlers.
    
    Args:
        name: Logger name
        log_dir: Directory for log files
        level: Logging level
        log_to_file: Enable file logging
        log_to_console: Enable console logging
    
    Returns:
        Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Formatter
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    # File handler
    if log_to_file and log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y-%m-%d")
        log_file = log_dir / f"{name}_{timestamp}.log"
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = "water_quality") -> logging.Logger:
    """Get existing logger or create new one."""
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        # Setup with defaults
        setup_logger(name, log_to_file=False)
    
    return logger


class TrainingLogger:
    """
    Logger specifically for training progress.
    """
    
    def __init__(
        self,
        log_dir: str,
        experiment_name: str = "experiment"
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiment_name = experiment_name
        self.logger = setup_logger(
            name=f"training_{experiment_name}",
            log_dir=str(self.log_dir)
        )
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'lr': []
        }
    
    def log_epoch(
        self,
        epoch: int,
        train_metrics: dict,
        val_metrics: dict,
        lr: float,
        time_elapsed: float = None
    ):
        """Log epoch results."""
        # Format metrics
        train_str = " | ".join([f"{k}: {v:.4f}" for k, v in train_metrics.items()])
        val_str = " | ".join([f"{k}: {v:.4f}" for k, v in val_metrics.items()])
        
        msg = f"Epoch {epoch:3d} | Train: {train_str} | Val: {val_str} | LR: {lr:.6f}"
        
        if time_elapsed:
            msg += f" | Time: {time_elapsed:.1f}s"
        
        self.logger.info(msg)
        
        # Update history
        self.history['train_loss'].append(train_metrics.get('loss', 0))
        self.history['val_loss'].append(val_metrics.get('loss', 0))
        self.history['lr'].append(lr)
        
        for key, value in train_metrics.items():
            if f'train_{key}' not in self.history:
                self.history[f'train_{key}'] = []
            self.history[f'train_{key}'].append(value)
        
        for key, value in val_metrics.items():
            if f'val_{key}' not in self.history:
                self.history[f'val_{key}'] = []
            self.history[f'val_{key}'].append(value)
    
    def log_message(self, message: str, level: str = "info"):
        """Log a message."""
        getattr(self.logger, level.lower())(message)
    
    def save_history(self, filename: str = "training_history.json"):
        """Save training history to JSON."""
        import json
        
        path = self.log_dir / filename
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        self.logger.info(f"History saved to {path}")


# Testing
if __name__ == "__main__":
    print("Testing logger utilities...")
    
    # Setup logger
    logger = setup_logger(
        name="test_logger",
        log_dir="logs/test",
        level=logging.DEBUG
    )
    
    logger.debug("Debug message")
    logger.info("Info message")
    logger.warning("Warning message")
    logger.error("Error message")
    
    # Test training logger
    train_logger = TrainingLogger(
        log_dir="logs/test",
        experiment_name="test_experiment"
    )
    
    for epoch in range(3):
        train_logger.log_epoch(
            epoch=epoch + 1,
            train_metrics={'loss': 0.5 - epoch * 0.1, 'iou': 0.7 + epoch * 0.05},
            val_metrics={'loss': 0.6 - epoch * 0.08, 'iou': 0.65 + epoch * 0.06},
            lr=0.001 * (0.9 ** epoch),
            time_elapsed=30.5
        )
    
    train_logger.save_history()
    
    print("\n✓ Logger tests passed!")