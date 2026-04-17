"""
Training script for instance segmentation model.
"""

import os
import sys
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import logging
from typing import Tuple
import numpy as np

from config import TrainConfig, DATA_ROOT
from models import create_model
from data.dataloader import MultiDatasetLoader, get_augmentation_transforms
from training.losses import CombinedLoss
from training.metrics import MetricsTracker


# ==================== LOGGING ====================
def setup_logging(log_dir: Path) -> logging.Logger:
    """Setup logging configuration."""
    log_dir.mkdir(parents=True, exist_ok=True)
    
    log_file = log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ]
    )
    
    return logging.getLogger(__name__)


# ==================== TRAINER ====================
class SegmentationTrainer:
    """Main trainer class."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler,
        device: str = "cuda",
        config = None,
        logger = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config or TrainConfig()
        self.logger = logger or logging.getLogger(__name__)
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_val_dice = 0.0
        self.no_improve_count = 0
        self.global_step = 0
        self.epoch = 0
    
    def train_epoch(self) -> Tuple[float, dict]:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        metrics_tracker = MetricsTracker()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch + 1} [Train]")
        
        for images, masks in pbar:
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Compute loss
            loss_dict = self.criterion(outputs, masks)
            loss = loss_dict['total']
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Track metrics
            with torch.no_grad():
                pred_mask = torch.sigmoid(outputs['mask'][:, 1, :, :])
                pred_binary = (pred_mask > 0.5).long()
                targets_binary = (masks > 0).long()
                metrics_tracker.update(pred_binary.float(), targets_binary.float())
            
            total_loss += loss.item()
            self.global_step += 1
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}',
            })
        
        avg_loss = total_loss / len(self.train_loader)
        metrics = metrics_tracker.get_averages()
        
        return avg_loss, metrics
    
    def val_epoch(self) -> Tuple[float, dict]:
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0.0
        metrics_tracker = MetricsTracker()
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {self.epoch + 1} [Val]")
        
        with torch.no_grad():
            for images, masks in pbar:
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                
                # Compute loss
                loss_dict = self.criterion(outputs, masks)
                loss = loss_dict['total']
                
                # Track metrics
                pred_mask = torch.sigmoid(outputs['mask'][:, 1, :, :])
                pred_binary = (pred_mask > 0.5).long()
                targets_binary = (masks > 0).long()
                metrics_tracker.update(pred_binary.float(), targets_binary.float())
                
                total_loss += loss.item()
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(self.val_loader)
        metrics = metrics_tracker.get_averages()
        
        return avg_loss, metrics
    
    def should_stop_early(self, val_loss: float) -> bool:
        """Check if training should stop early."""
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            self.no_improve_count = 0
        else:
            self.no_improve_count += 1
        
        if self.no_improve_count >= self.config.early_stopping_patience:
            self.logger.warning(
                f"Early stopping triggered after {self.no_improve_count} "
                f"epochs without improvement"
            )
            return True
        
        return False
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint_dir = self.config.checkpoint_dir
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
        }
        
        if is_best:
            save_path = checkpoint_dir / "model_best.pth"
        else:
            save_path = checkpoint_dir / f"checkpoint_epoch_{self.epoch:03d}.pth"
        
        torch.save(checkpoint, save_path)
        self.logger.info(f"Saved checkpoint: {save_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        self.logger.info(f"Loaded checkpoint: {checkpoint_path}")
    
    def train(self, num_epochs: int):
        """Full training loop."""
        self.logger.info("Starting training...")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()) / 1e6:.2f}M")
        
        for epoch in range(num_epochs):
            self.epoch = epoch
            
            # Train
            train_loss, train_metrics = self.train_epoch()
            
            # Validate
            val_loss, val_metrics = self.val_epoch()
            
            # Update scheduler
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()
            
            # Log metrics
            self.logger.info(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Dice: {val_metrics['dice']:.4f}"
            )
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.logger.info(f"✓ Best model! Val Loss: {val_loss:.4f}")
                self.save_checkpoint(is_best=True)
                self.best_val_dice = val_metrics['dice']
            
            # Periodic checkpoint
            if (epoch + 1) % self.config.save_interval == 0:
                self.save_checkpoint(is_best=False)
            
            # Early stopping
            if self.should_stop_early(val_loss):
                break
        
        self.logger.info("Training complete!")
        self.logger.info(f"Best validation Dice: {self.best_val_dice:.4f}")


# ==================== MAIN ====================
def main():
    """Main training script."""
    
    # Setup
    logger = setup_logging(TrainConfig.log_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Load datasets
    logger.info("Loading datasets...")
    dataset_loader = MultiDatasetLoader()
    loaded = dataset_loader.load_all_datasets()
    
    if loaded == 0:
        logger.error("No datasets loaded! Please download datasets first.")
        logger.info("Run: python data/download_datasets.py")
        return
    
    # Get transforms
    transform_train = get_augmentation_transforms(
        image_size=TrainConfig.input_size,
        train=True,
    )
    transform_val = get_augmentation_transforms(
        image_size=TrainConfig.input_size,
        train=False,
    )
    
    # Get dataloaders
    logger.info("Creating dataloaders...")
    train_loader, val_loader, test_loader = dataset_loader.get_dataloaders(
        batch_size=TrainConfig.batch_size,
        num_workers=TrainConfig.num_workers,
        train_split=0.7,
        val_split=0.15,
        transform_train=transform_train,
        transform_val=transform_val,
        size=TrainConfig.input_size,
    )
    
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Val batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")
    
    # Create model
    logger.info("Creating model...")
    model = create_model(
        num_classes=2,
        pretrained=True,
        device=device,
    )
    
    # Create loss function
    criterion = CombinedLoss(
        lovasz_weight=TrainConfig.loss_weights['lovasz'],
        boundary_weight=TrainConfig.loss_weights['boundary'],
        dice_weight=TrainConfig.loss_weights['dice'],
        num_classes=2,
    ).to(device)
    
    # Create optimizer with separate learning rates
    backbone_params = model.get_backbone_params()
    head_params = model.get_head_params()
    
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': TrainConfig.learning_rate * 0.1},
        {'params': head_params, 'lr': TrainConfig.learning_rate},
    ], weight_decay=TrainConfig.weight_decay)
    
    # Create scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=10,
        T_mult=2,
        eta_min=1e-6,
    )
    
    # Create trainer
    trainer = SegmentationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=TrainConfig,
        logger=logger,
    )
    
    # Train
    trainer.train(num_epochs=TrainConfig.num_epochs)
    
    logger.info("Training finished!")


if __name__ == "__main__":
    main()
