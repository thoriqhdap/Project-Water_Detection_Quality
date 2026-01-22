#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Train Segmentation Model

Training script untuk water segmentation model.
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from src.models.segmentation import WaterSegmentationModel
from src.data.segmentation_dataset import WaterSegmentationDataset
from src.data.transforms import get_segmentation_transforms
from src.training.losses import get_segmentation_loss
from src.training.segmentation_trainer import SegmentationTrainer
from src.utils.config import load_config
from src.utils.logger import setup_logger
from src.utils.checkpoint import save_checkpoint


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train segmentation model")
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="configs/training/segmentation.yaml",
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
    log_dir = Path(config.get("logging", {}).get("tensorboard_dir", "logs/tensorboard/segmentation"))
    log_dir = log_dir / timestamp
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logger = setup_logger(
        name="segmentation_training",
        log_dir=str(log_dir),
        level="INFO"
    )
    
    logger.info("=" * 60)
    logger.info("SEGMENTATION MODEL TRAINING")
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
    model = WaterSegmentationModel(
        architecture=model_config.get("name", "unet"),
        encoder_name=model_config.get("encoder_name", "resnet34"),
        encoder_weights=model_config.get("encoder_weights", "imagenet"),
        num_classes=model_config.get("num_classes", 1),
    )
    
    model_info = model.get_model_info()
    logger.info(f"Architecture: {model_info['architecture']}")
    logger.info(f"Encoder: {model_info['encoder']}")
    logger.info(f"Parameters: {model_info['total_params']:,}")
    
    # Create datasets
    logger.info("\nLoading datasets...")
    
    train_transform = get_segmentation_transforms(
        split="train",
        image_size=data_config.get("image_size", 512)
    )
    val_transform = get_segmentation_transforms(
        split="val",
        image_size=data_config.get("image_size", 512)
    )
    
    train_dataset = WaterSegmentationDataset(
        images_dir=data_config.get("train_images_dir", "data/processed/segmentation/train/images"),
        masks_dir=data_config.get("train_masks_dir", "data/processed/segmentation/train/masks"),
        transform=train_transform,
    )
    
    val_dataset = WaterSegmentationDataset(
        images_dir=data_config.get("val_images_dir", "data/processed/segmentation/val/images"),
        masks_dir=data_config.get("val_masks_dir", "data/processed/segmentation/val/masks"),
        transform=val_transform,
    )
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    
    # Create data loaders
    batch_size = data_config.get("batch_size", 4)
    num_workers = data_config.get("num_workers", 2)
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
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
    criterion = get_segmentation_loss(
        loss_name=loss_config.get("name", "bce_dice"),
        bce_weight=loss_config.get("bce_weight", 0.5),
        dice_weight=loss_config.get("dice_weight", 0.5),
    )
    
    logger.info(f"Loss: {type(criterion).__name__}")
    
    # Create optimizer
    opt_config = train_config.get("optimizer", {})
    optimizer = optim.AdamW(
        model.parameters(),
        lr=opt_config.get("lr", 1e-4),
        weight_decay=opt_config.get("weight_decay", 1e-4),
    )
    
    # Create scheduler
    sched_config = train_config.get("scheduler", {})
    epochs = train_config.get("epochs", 50)
    
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=sched_config.get("eta_min", 1e-6),
    )
    
    # Create trainer
    trainer_config = {
        "use_amp": train_config.get("use_amp", True),
        "grad_clip": train_config.get("grad_clip", 1.0),
        "accumulation_steps": train_config.get("accumulation_steps", 1),
    }
    
    trainer = SegmentationTrainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        scheduler=scheduler,
        config=trainer_config,
    )
    
    # Setup callbacks
    checkpoint_config = config.get("checkpoint", {})
    checkpoint_dir = checkpoint_config.get("save_dir", "checkpoints/segmentation")
    
    trainer.setup_callbacks(
        checkpoint_dir=checkpoint_dir,
        monitor=checkpoint_config.get("monitor", "val_iou"),
        mode=checkpoint_config.get("mode", "max"),
        patience=config.get("early_stopping", {}).get("patience", 10),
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
    
    logger.info(f"\n✓ Training complete!")
    logger.info(f"  Checkpoints: {checkpoint_dir}")
    logger.info(f"  Logs: {log_dir}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())