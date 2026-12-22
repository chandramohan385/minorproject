"""
Training Script for Urban Change Detection.

Trains the Deep Multiscale Change Detection Network on LEVIR-CD dataset.
Features:
- Mixed precision training (AMP) for RTX 3050
- Gradient accumulation for effective larger batch sizes
- Cosine annealing learning rate schedule
- Early stopping based on validation F1
- TensorBoard logging
- Best model checkpointing

Usage:
    python train.py
    python train.py --epochs 50 --batch_size 4 --lr 1e-4
"""

import os
import sys
import time
import json
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import config
from models.change_detector import build_model
from utils.dataset import get_dataloaders
from utils.losses import get_loss_function
from utils.metrics import MetricTracker, print_metrics_table
from utils.visualization import visualize_batch, plot_training_curves


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Train Change Detection Model")
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Training batch size")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision training")
    return parser.parse_args()


def train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, epoch, cfg):
    """
    Train for one epoch.
    
    Args:
        model: The change detection model.
        train_loader: Training data loader.
        criterion: Loss function.
        optimizer: Optimizer.
        scaler: GradScaler for mixed precision.
        device: Device to train on.
        epoch: Current epoch number.
        cfg: Configuration.
        
    Returns:
        dict: Training metrics for the epoch.
    """
    model.train()
    metric_tracker = MetricTracker(threshold=cfg.THRESHOLD)
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Train]", 
                ncols=120, leave=True)
    
    optimizer.zero_grad()
    
    for batch_idx, batch in enumerate(pbar):
        img_a = batch['img_a'].to(device, non_blocking=True)
        img_b = batch['img_b'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        
        # Forward pass with mixed precision
        with autocast(enabled=cfg.USE_AMP):
            outputs = model(img_a, img_b)
            
            if isinstance(criterion, nn.Module) and hasattr(criterion, 'base_loss'):
                # Deep supervision loss
                loss, loss_dict = criterion(outputs, mask)
            else:
                loss = criterion(outputs['main'], mask)
                loss_dict = {'total': loss.item(), 'main': loss.item()}
            
            # Scale loss for gradient accumulation
            loss = loss / cfg.GRAD_ACCUMULATION
        
        # Backward pass
        scaler.scale(loss).backward()
        
        # Gradient accumulation step
        if (batch_idx + 1) % cfg.GRAD_ACCUMULATION == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        # Update metrics
        with torch.no_grad():
            pred = torch.sigmoid(outputs['main'])
            metric_tracker.update(pred, mask, loss=loss_dict['total'])
        
        # Update progress bar
        metrics = metric_tracker.compute()
        pbar.set_postfix({
            'loss': f"{metrics['avg_loss']:.4f}",
            'F1': f"{metrics['f1']:.4f}",
            'IoU': f"{metrics['iou']:.4f}",
        })
    
    return metric_tracker.compute()


@torch.no_grad()
def validate(model, val_loader, criterion, device, cfg, epoch=0, save_vis=False):
    """
    Validate the model.
    
    Args:
        model: The change detection model.
        val_loader: Validation data loader.
        criterion: Loss function.
        device: Device.
        cfg: Configuration.
        epoch: Current epoch for visualization saving.
        save_vis: Whether to save sample visualizations.
        
    Returns:
        dict: Validation metrics.
    """
    model.eval()
    metric_tracker = MetricTracker(threshold=cfg.THRESHOLD)
    
    pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{cfg.EPOCHS} [Val]",
                ncols=120, leave=True)
    
    vis_saved = False
    
    for batch_idx, batch in enumerate(pbar):
        img_a = batch['img_a'].to(device, non_blocking=True)
        img_b = batch['img_b'].to(device, non_blocking=True)
        mask = batch['mask'].to(device, non_blocking=True)
        
        with autocast(enabled=cfg.USE_AMP):
            outputs = model(img_a, img_b)
            
            if isinstance(criterion, nn.Module) and hasattr(criterion, 'base_loss'):
                loss, loss_dict = criterion(outputs, mask)
            else:
                loss = criterion(outputs['main'], mask)
                loss_dict = {'total': loss.item()}
        
        pred = torch.sigmoid(outputs['main'])
        metric_tracker.update(pred, mask, loss=loss_dict['total'])
        
        # Save sample visualizations
        if save_vis and not vis_saved and batch_idx == 0:
            vis_dir = os.path.join(cfg.RESULTS_DIR, "visualizations")
            visualize_batch(batch, pred.cpu(), vis_dir, epoch=epoch, max_samples=cfg.VIS_SAMPLES)
            vis_saved = True
        
        metrics = metric_tracker.compute()
        pbar.set_postfix({
            'loss': f"{metrics['avg_loss']:.4f}",
            'F1': f"{metrics['f1']:.4f}",
            'IoU': f"{metrics['iou']:.4f}",
        })
    
    return metric_tracker.compute()


def save_checkpoint(model, optimizer, scheduler, scaler, epoch, metrics, history, cfg, is_best=False):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'scaler_state_dict': scaler.state_dict() if scaler else None,
        'metrics': metrics,
        'config': config.get_config_dict(),
    }
    
    # Save latest
    path = os.path.join(cfg.CHECKPOINT_DIR, "latest.pth")
    torch.save(checkpoint, path)
    
    # Save best
    if is_best:
        best_path = os.path.join(cfg.CHECKPOINT_DIR, "best_model.pth")
        torch.save(checkpoint, best_path)
        print(f"  ★ Best model saved! F1={metrics['f1']:.4f}, IoU={metrics['iou']:.4f}")
    
    # Save periodic
    if (epoch + 1) % cfg.SAVE_INTERVAL == 0:
        periodic_path = os.path.join(cfg.CHECKPOINT_DIR, f"epoch_{epoch+1:03d}.pth")
        torch.save(checkpoint, periodic_path)
    
    # Save training history
    history_path = os.path.join(cfg.RESULTS_DIR, "training_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)


def main():
    """Main training function."""
    args = parse_args()
    
    # Override config with command-line arguments
    if args.epochs is not None:
        config.EPOCHS = args.epochs
        config.T_MAX = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.lr is not None:
        config.LEARNING_RATE = args.lr
    if args.no_amp:
        config.USE_AMP = False
    
    cfg = config
    
    # Print configuration
    print("=" * 60)
    print("  Urban Change Detection - Training")
    print("=" * 60)
    for k, v in config.get_config_dict().items():
        print(f"  {k:25s}: {v}")
    print("=" * 60)
    
    device = cfg.DEVICE
    print(f"\nDevice: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Build model
    print("\nBuilding model...")
    model = build_model(cfg)
    model = model.to(device)
    total, trainable = model.count_parameters()
    print(f"Total parameters:     {total:>12,}")
    print(f"Trainable parameters: {trainable:>12,}")
    
    # Build data loaders
    print("\nLoading dataset...")
    train_loader, val_loader, _ = get_dataloaders(cfg)
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    
    # Loss function
    criterion = get_loss_function(cfg)
    
    # Optimizer with differential learning rates
    param_groups = model.get_parameter_groups(lr=cfg.LEARNING_RATE)
    optimizer = optim.AdamW(
        param_groups,
        lr=cfg.LEARNING_RATE,
        weight_decay=cfg.WEIGHT_DECAY,
        betas=cfg.BETAS,
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=cfg.T_MAX, 
        eta_min=cfg.MIN_LR,
    )
    
    # Mixed precision scaler
    scaler = GradScaler(enabled=cfg.USE_AMP)
    
    # Resume from checkpoint
    start_epoch = 0
    best_f1 = 0.0
    patience_counter = 0
    
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"\nResuming from checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            if checkpoint['scheduler_state_dict']:
                scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            if checkpoint['scaler_state_dict']:
                scaler.load_state_dict(checkpoint['scaler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_f1 = checkpoint['metrics'].get('f1', 0.0)
            print(f"Resumed from epoch {start_epoch}, best F1={best_f1:.4f}")
    
    # TensorBoard writer
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(os.path.join(cfg.LOG_DIR, f"run_{timestamp}"))
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_f1': [], 'val_f1': [],
        'val_iou': [], 'val_precision': [], 'val_recall': [],
    }
    
    # Training loop
    print(f"\n{'='*60}")
    print(f"  Starting training for {cfg.EPOCHS - start_epoch} epochs...")
    print(f"{'='*60}\n")
    
    total_start_time = time.time()
    
    for epoch in range(start_epoch, cfg.EPOCHS):
        epoch_start = time.time()
        
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, cfg
        )
        
        # Validate
        save_vis = (epoch % 5 == 0) or (epoch == cfg.EPOCHS - 1)
        val_metrics = validate(
            model, val_loader, criterion, device, cfg, epoch=epoch, save_vis=save_vis
        )
        
        # Update scheduler
        scheduler.step()
        
        # Update history
        history['train_loss'].append(train_metrics['avg_loss'])
        history['val_loss'].append(val_metrics['avg_loss'])
        history['train_f1'].append(train_metrics['f1'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_iou'].append(val_metrics['iou'])
        history['val_precision'].append(val_metrics['precision'])
        history['val_recall'].append(val_metrics['recall'])
        
        # TensorBoard logging
        writer.add_scalar('Loss/train', train_metrics['avg_loss'], epoch)
        writer.add_scalar('Loss/val', val_metrics['avg_loss'], epoch)
        writer.add_scalar('F1/train', train_metrics['f1'], epoch)
        writer.add_scalar('F1/val', val_metrics['f1'], epoch)
        writer.add_scalar('IoU/val', val_metrics['iou'], epoch)
        writer.add_scalar('Precision/val', val_metrics['precision'], epoch)
        writer.add_scalar('Recall/val', val_metrics['recall'], epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Check if best
        is_best = val_metrics['f1'] > best_f1
        if is_best:
            best_f1 = val_metrics['f1']
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Save checkpoint
        save_checkpoint(model, optimizer, scheduler, scaler, epoch, val_metrics, history, cfg, is_best)
        
        # Epoch summary
        epoch_time = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n  Epoch {epoch+1}/{cfg.EPOCHS} Summary ({epoch_time:.1f}s):")
        print(f"  Train - Loss: {train_metrics['avg_loss']:.4f}, F1: {train_metrics['f1']:.4f}")
        print(f"  Val   - Loss: {val_metrics['avg_loss']:.4f}, F1: {val_metrics['f1']:.4f}, "
              f"IoU: {val_metrics['iou']:.4f}, Pre: {val_metrics['precision']:.4f}, "
              f"Rec: {val_metrics['recall']:.4f}")
        print(f"  LR: {current_lr:.2e}, Best F1: {best_f1:.4f}, Patience: {patience_counter}/{cfg.EARLY_STOPPING_PATIENCE}")
        
        # Early stopping
        if patience_counter >= cfg.EARLY_STOPPING_PATIENCE:
            print(f"\n  ⚠ Early stopping triggered after {cfg.EARLY_STOPPING_PATIENCE} epochs without improvement.")
            break
    
    # Training complete
    total_time = time.time() - total_start_time
    print(f"\n{'='*60}")
    print(f"  Training Complete!")
    print(f"  Total time: {total_time/60:.1f} minutes")
    print(f"  Best validation F1: {best_f1:.4f}")
    print(f"{'='*60}")
    
    # Save training curves
    plot_training_curves(history, save_path=os.path.join(cfg.RESULTS_DIR, "training_curves.png"))
    
    # Close TensorBoard writer
    writer.close()
    
    print(f"\nResults saved to: {cfg.RESULTS_DIR}")
    print(f"Best model saved to: {os.path.join(cfg.CHECKPOINT_DIR, 'best_model.pth')}")
    print(f"TensorBoard logs: {cfg.LOG_DIR}")
    print(f"\nTo view TensorBoard: tensorboard --logdir={cfg.LOG_DIR}")


if __name__ == "__main__":
    main()
