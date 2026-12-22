"""
Evaluation Script for Urban Change Detection.

Loads a trained model checkpoint and evaluates it on the test set,
computing all metrics and generating visual comparisons.

Usage:
    python evaluate.py
    python evaluate.py --checkpoint checkpoints/best_model.pth
    python evaluate.py --save_all  # Save all test predictions
"""

import os
import sys
import argparse
import json

import torch
from torch.cuda.amp import autocast
from tqdm import tqdm

import config
from models.change_detector import build_model
from utils.dataset import get_dataloaders
from utils.losses import get_loss_function
from utils.metrics import MetricTracker, print_metrics_table
from utils.visualization import visualize_predictions, visualize_batch


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Change Detection Model")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint (default: checkpoints/best_model.pth)")
    parser.add_argument("--save_all", action="store_true",
                        help="Save visualizations for all test samples")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Prediction threshold")
    return parser.parse_args()


def evaluate(model, test_loader, criterion, device, cfg, save_dir, save_all=False):
    """
    Evaluate model on test set.
    
    Args:
        model: Trained model.
        test_loader: Test data loader.
        criterion: Loss function.
        device: Device.
        cfg: Configuration.
        save_dir: Directory to save results.
        save_all: Whether to save all predictions.
        
    Returns:
        dict: Test metrics.
    """
    model.eval()
    metric_tracker = MetricTracker(threshold=cfg.THRESHOLD)
    
    vis_dir = os.path.join(save_dir, "test_predictions")
    os.makedirs(vis_dir, exist_ok=True)
    
    sample_count = 0
    
    pbar = tqdm(test_loader, desc="Evaluating", ncols=100)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(pbar):
            img_a = batch['img_a'].to(device, non_blocking=True)
            img_b = batch['img_b'].to(device, non_blocking=True)
            mask = batch['mask'].to(device, non_blocking=True)
            
            with autocast(enabled=cfg.USE_AMP):
                outputs = model(img_a, img_b)
            
            pred = torch.sigmoid(outputs['main'])
            
            # Compute loss
            if isinstance(criterion, torch.nn.Module) and hasattr(criterion, 'base_loss'):
                loss, loss_dict = criterion(outputs, mask)
            else:
                loss = criterion(outputs['main'], mask)
                loss_dict = {'total': loss.item()}
            
            metric_tracker.update(pred, mask, loss=loss_dict['total'])
            
            # Save visualizations
            if save_all or batch_idx < 5:  # Save first 5 batches by default
                for i in range(img_a.shape[0]):
                    if not save_all and sample_count >= 20:
                        break
                    
                    filename = batch['filename'][i] if 'filename' in batch else f"sample_{sample_count}"
                    save_path = os.path.join(vis_dir, f"{filename}.png")
                    
                    visualize_predictions(
                        img_a=img_a[i].cpu(),
                        img_b=img_b[i].cpu(),
                        mask=mask[i].cpu(),
                        pred=pred[i].cpu(),
                        save_path=save_path,
                        title=filename,
                    )
                    sample_count += 1
            
            # Update progress bar
            metrics = metric_tracker.compute()
            pbar.set_postfix({
                'F1': f"{metrics['f1']:.4f}",
                'IoU': f"{metrics['iou']:.4f}",
            })
    
    return metric_tracker.compute()


def main():
    args = parse_args()
    cfg = config
    
    if args.threshold:
        cfg.THRESHOLD = args.threshold
    
    device = cfg.DEVICE
    
    # Find checkpoint
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = os.path.join(cfg.CHECKPOINT_DIR, "best_model.pth")
    
    if not os.path.isfile(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train the model first or specify a valid checkpoint path.")
        sys.exit(1)
    
    print("=" * 60)
    print("  Urban Change Detection - Evaluation")
    print("=" * 60)
    print(f"  Checkpoint: {checkpoint_path}")
    print(f"  Device: {device}")
    print(f"  Threshold: {cfg.THRESHOLD}")
    
    # Build model
    print("\nBuilding model...")
    model = build_model(cfg)
    
    # Load checkpoint
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    epoch = checkpoint.get('epoch', 'N/A')
    print(f"Checkpoint epoch: {epoch}")
    
    if 'metrics' in checkpoint:
        print(f"Checkpoint val metrics: F1={checkpoint['metrics'].get('f1', 'N/A'):.4f}")
    
    # Build data loaders
    print("\nLoading test dataset...")
    _, _, test_loader = get_dataloaders(cfg)
    print(f"Test batches: {len(test_loader)}")
    
    # Loss function
    criterion = get_loss_function(cfg)
    
    # Evaluate
    save_dir = os.path.join(cfg.RESULTS_DIR, "evaluation")
    os.makedirs(save_dir, exist_ok=True)
    
    print("\nRunning evaluation...")
    test_metrics = evaluate(
        model, test_loader, criterion, device, cfg, 
        save_dir=save_dir, save_all=args.save_all
    )
    
    # Print results
    print_metrics_table(test_metrics, "Test Set Results")
    
    # Save metrics to JSON
    metrics_path = os.path.join(save_dir, "test_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump({k: float(v) if isinstance(v, (int, float)) else v 
                   for k, v in test_metrics.items()}, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")
    print(f"Visualizations saved to: {os.path.join(save_dir, 'test_predictions')}")


if __name__ == "__main__":
    main()
