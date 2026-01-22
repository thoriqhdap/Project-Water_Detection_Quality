#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train Classification Model

Training script untuk water quality classification model.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from src.models.classification import create_classifier
from src.data.classification_dataset import WaterClassificationDataset, create_classification_dataloader
from src.data.transforms import get_classification_transforms
from src.training.losses import get_classification_loss
from src.training.classification_trainer import ClassificationTrainer
from src.utils.config import load_config
from src.utils.logger import setup_logger


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train classification model")
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/training/classification.yaml",
        help="Config file path"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device (cuda/cpu/auto)"
    )
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup logging
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(config.get("logging", {}).get("tensorboard_dir", "logs/tensorboard/classification"))
    log_dir = log_dir / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logger(
        name="classification_training",
        log_dir=str(log_dir),
        level="INFO"
    )
    
    logger.info("=" * 60)
    logger.info("CLASSIFICATION MODEL TRAINING")
    logger.info("=" * 60)
    
    # Device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    logger.info(f"Device: {device}")
    
    if device == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Get config values
    model_config = config.get("model", {})
    data_config = config.get("data", {})
    train_config = config.get("training", {})
    
    # Create model
    logger.info("\nCreating model...")
    model = create_classifier(
        backbone=model_config.get("name", "efficientnet_b2"),
        num_classes=model_config.get("num_classes", 4),
        pretrained=model_config.get("pretrained", True),
        dropout=model_config.get("dropout", 0.3),
    )
    
    model_info = model.get_model_info()
    logger.info(f"Backbone: {model_info['backbone']}")
    logger.info(f"Num classes: {model_info['num_classes']}")
    logger.info(f"Parameters: {model_info['total_params']:,}")
    
    # Create datasets
    logger.info("\nLoading datasets...")
    
    train_transform = get_classification_transforms(
        split="train",
        image_size=data_config.get("image_size", 260)
    )
    val_transform = get_classification_transforms(
        split="val",
        image_size=data_config.get("image_size", 260)
    )
    
    class_names = model_config.get("class_names", [
        'Bersih', 'Sedikit_Kotor', 'Kotor', 'Sangat_Tercemar'
    ])
    
    train_dataset = WaterClassificationDataset(
        root_dir=data_config.get("train_dir", "data/processed/classification/splits/train"),
        transform=train_transform,
        class_names=class_names,
    )
    
    val_dataset = WaterClassificationDataset(
        root_dir=data_config.get("val_dir", "data/processed/classification/splits/val"),
        transform=val_transform,
        class_names=class_names,
    )
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    logger.info(f"Class distribution: {train_dataset.class_counts}")
    
    # Create data loaders
    batch_size = data_config.get("batch_size", 16)
    num_workers = data_config.get("num_workers", 2)
    use_weighted_sampler = data_config.get("use_weighted_sampler", True)
    
    train_loader = create_classification_dataloader(
        root_dir=data_config.get("train_dir"),
        transform=train_transform,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        use_weighted_sampler=use_weighted_sampler,
        class_names=class_names,
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    
    # Create loss function
    loss_config = train_config.get("loss", {})
    
    # Get class weights
    class_weights = train_dataset.get_class_weights().to(device)
    
    criterion = get_classification_loss(
        loss_name=loss_config.get("name", "cross_entropy"),
        weight=class_weights if loss_config.get("use_weights", True) else None,
        label_smoothing=loss_config.get("label_smoothing", 0.1),
    )
    
    logger.info(f"Loss: {type(criterion).__name__}")
    logger.info(f"Class weights: {class_weights.tolist()}")
    
    # Create optimizer
    opt_config = train_config.get("optimizer", {})
    optimizer = optim.AdamW(
        model.parameters(),
        lr=opt_config.get("lr", 1e-4),
        weight_decay=opt_config.get("weight_decay", 0.01),
    )
    
    # Create scheduler with warmup
    sched_config = train_config.get("scheduler", {})
    epochs = train_config.get("epochs", 30)
    warmup_epochs = sched_config.get("warmup_epochs", 3)
    
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    
    main_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs - warmup_epochs,
        eta_min=sched_config.get("eta_min", 1e-6),
    )
    
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, main_scheduler],
        milestones=[warmup_epochs],
    )
    
    # Create trainer
    trainer_config = {
        "use_amp": train_config.get("use_amp", True),
        "grad_clip": train_config.get("grad_clip", 1.0),
        "accumulation_steps": train_config.get("accumulation_steps", 1),
    }
    
    trainer = ClassificationTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        config=trainer_config,
        num_classes=model_config.get("num_classes", 4),
        class_names=class_names,
    )
    
    # Setup callbacks
    checkpoint_config = config.get("checkpoint", {})
    checkpoint_dir = checkpoint_config.get("save_dir", "checkpoints/classification")
    
    trainer.setup_callbacks(
        checkpoint_dir=checkpoint_dir,
        monitor=checkpoint_config.get("monitor", "val_f1_macro"),
        mode=checkpoint_config.get("mode", "max"),
        patience=config.get("early_stopping", {}).get("patience", 8),
        save_every=checkpoint_config.get("save_every", 5),
    )
    
    # Resume if specified
    start_epoch = 0
    if args.resume:
        checkpoint = trainer.load_checkpoint(args.resume)
        start_epoch = checkpoint.get("epoch", 0) + 1
        logger.info(f"Resumed from epoch {start_epoch}")
    
    # Train
    logger.info("\nStarting training...")
    
    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
        start_epoch=start_epoch,
    )
    
    # Save training history
    history_path = log_dir / "training_history.json"
    trainer.save_history(str(history_path))
    
    # Print final classification report
    logger.info("\n" + "=" * 60)
    logger.info("FINAL CLASSIFICATION REPORT")
    logger.info("=" * 60)
    logger.info("\n" + trainer.get_classification_report())
    
    logger.info(f"\n✓ Training complete!")
    logger.info(f"  Checkpoints: {checkpoint_dir}")
    logger.info(f"  Logs: {log_dir}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())