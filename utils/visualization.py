"""
Visualization Utilities for Change Detection.

Provides functions to visualize:
- Side-by-side comparisons of image pairs and change maps
- Color-coded error analysis (TP=white, FP=red, FN=blue, TN=black)
- Training curves (loss, F1, IoU over epochs)
- Sample predictions during validation
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch


# ImageNet denormalization
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def denormalize(tensor):
    """
    Denormalize an image tensor from ImageNet normalization.
    
    Args:
        tensor (Tensor or ndarray): Image tensor (3, H, W) or (H, W, 3).
        
    Returns:
        ndarray: Denormalized image (H, W, 3) in [0, 1] range.
    """
    if isinstance(tensor, torch.Tensor):
        img = tensor.cpu().numpy()
    else:
        img = tensor.copy()
    
    if img.shape[0] == 3:  # (3, H, W) → (H, W, 3)
        img = img.transpose(1, 2, 0)
    
    img = img * STD + MEAN
    img = np.clip(img, 0, 1)
    
    return img


def create_error_map(pred, target):
    """
    Create a color-coded error analysis map.
    
    Colors:
        - White (1,1,1): True Positive (correctly detected change)
        - Red (1,0,0): False Positive (false alarm)
        - Blue (0,0,1): False Negative (missed change)
        - Black (0,0,0): True Negative (correctly identified no-change)
    
    Args:
        pred (ndarray): Binary prediction (H, W), values 0 or 1.
        target (ndarray): Binary ground truth (H, W), values 0 or 1.
        
    Returns:
        ndarray: Color-coded error map (H, W, 3) in [0, 1].
    """
    h, w = pred.shape[:2]
    error_map = np.zeros((h, w, 3), dtype=np.float32)
    
    tp = (pred == 1) & (target == 1)
    fp = (pred == 1) & (target == 0)
    fn = (pred == 0) & (target == 1)
    # tn stays black (0, 0, 0)
    
    error_map[tp] = [1.0, 1.0, 1.0]   # White - correct change
    error_map[fp] = [1.0, 0.3, 0.3]   # Red - false alarm
    error_map[fn] = [0.3, 0.3, 1.0]   # Blue - missed change
    
    return error_map


def visualize_predictions(img_a, img_b, mask, pred, save_path=None, title=None):
    """
    Visualize a single prediction with 5-panel layout.
    
    Panels: Image A | Image B | Ground Truth | Prediction | Error Map
    
    Args:
        img_a (Tensor/ndarray): Pre-change image (3, H, W) normalized.
        img_b (Tensor/ndarray): Post-change image (3, H, W) normalized.
        mask (Tensor/ndarray): Ground truth mask (1, H, W) or (H, W).
        pred (Tensor/ndarray): Predicted mask (1, H, W) or (H, W).
        save_path (str, optional): Path to save the figure.
        title (str, optional): Figure title.
    """
    # Convert to numpy
    img_a_np = denormalize(img_a)
    img_b_np = denormalize(img_b)
    
    if isinstance(mask, torch.Tensor):
        mask_np = mask.cpu().numpy()
    else:
        mask_np = mask
    if mask_np.ndim == 3:
        mask_np = mask_np.squeeze(0)
    
    if isinstance(pred, torch.Tensor):
        pred_np = pred.cpu().numpy()
    else:
        pred_np = pred
    if pred_np.ndim == 3:
        pred_np = pred_np.squeeze(0)
    
    # Binarize prediction if needed
    if pred_np.max() <= 1.0 and pred_np.min() >= 0:
        pred_binary = (pred_np > 0.5).astype(np.float32)
    else:
        pred_binary = pred_np
    
    # Create error map
    error_map = create_error_map(pred_binary, mask_np)
    
    # Create figure
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    
    panels = [
        ("Image A (Before)", img_a_np),
        ("Image B (After)", img_b_np),
        ("Ground Truth", mask_np),
        ("Prediction", pred_binary),
        ("Error Analysis", error_map),
    ]
    
    for ax, (name, img) in zip(axes, panels):
        if img.ndim == 2:
            ax.imshow(img, cmap='gray', vmin=0, vmax=1)
        else:
            ax.imshow(img)
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.axis('off')
    
    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close(fig)
    else:
        plt.show()
    
    return fig


def visualize_batch(batch, predictions, save_dir, epoch=0, max_samples=4):
    """
    Visualize a batch of predictions and save to disk.
    
    Args:
        batch (dict): Batch from dataloader with 'img_a', 'img_b', 'mask'.
        predictions (Tensor): Model predictions (B, 1, H, W).
        save_dir (str): Directory to save visualizations.
        epoch (int): Current epoch number.
        max_samples (int): Maximum number of samples to visualize.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    n = min(max_samples, batch['img_a'].shape[0])
    
    for i in range(n):
        save_path = os.path.join(save_dir, f"epoch{epoch:03d}_sample{i}.png")
        visualize_predictions(
            img_a=batch['img_a'][i],
            img_b=batch['img_b'][i],
            mask=batch['mask'][i],
            pred=predictions[i],
            save_path=save_path,
            title=f"Epoch {epoch} - {batch.get('filename', [''])[i]}",
        )


def plot_training_curves(history, save_path=None):
    """
    Plot training and validation metrics over epochs.
    
    Args:
        history (dict): Training history with keys like:
            'train_loss', 'val_loss', 'val_f1', 'val_iou', etc.
            Each value is a list of values per epoch.
        save_path (str, optional): Path to save the figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    epochs = range(1, len(history.get('train_loss', [0])) + 1)
    
    # Plot 1: Loss
    ax = axes[0, 0]
    if 'train_loss' in history:
        ax.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    if 'val_loss' in history:
        ax.plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    ax.set_title('Loss', fontsize=13, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: F1 Score
    ax = axes[0, 1]
    if 'val_f1' in history:
        ax.plot(epochs, history['val_f1'], 'g-', label='Val F1', linewidth=2)
    if 'train_f1' in history:
        ax.plot(epochs, history['train_f1'], 'b--', label='Train F1', linewidth=1.5)
    ax.set_title('F1 Score', fontsize=13, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('F1')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: IoU
    ax = axes[1, 0]
    if 'val_iou' in history:
        ax.plot(epochs, history['val_iou'], 'purple', label='Val IoU', linewidth=2)
    ax.set_title('IoU (Jaccard Index)', fontsize=13, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('IoU')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Precision & Recall
    ax = axes[1, 1]
    if 'val_precision' in history:
        ax.plot(epochs, history['val_precision'], 'orange', label='Val Precision', linewidth=2)
    if 'val_recall' in history:
        ax.plot(epochs, history['val_recall'], 'cyan', label='Val Recall', linewidth=2)
    ax.set_title('Precision & Recall', fontsize=13, fontweight='bold')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Score')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Training Progress', fontsize=15, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"Training curves saved to {save_path}")
    else:
        plt.show()
    
    return fig


def create_change_map_overlay(img_b, pred, alpha=0.4):
    """
    Create an overlay of predicted change map on Image B.
    
    Args:
        img_b (ndarray): Post-change image (H, W, 3) in [0, 1].
        pred (ndarray): Binary prediction (H, W).
        alpha (float): Overlay transparency.
        
    Returns:
        ndarray: Overlay image (H, W, 3).
    """
    overlay = img_b.copy()
    
    # Create colored overlay (red for changes)
    change_mask = pred > 0.5
    overlay[change_mask, 0] = 1.0  # Red channel
    overlay[change_mask, 1] *= 0.3
    overlay[change_mask, 2] *= 0.3
    
    # Blend
    result = (1 - alpha) * img_b + alpha * overlay
    result = np.clip(result, 0, 1)
    
    return result


if __name__ == "__main__":
    # Test visualization with dummy data
    print("Testing visualization utilities...")
    
    # Create dummy data
    img = torch.randn(3, 256, 256)
    mask = torch.randint(0, 2, (1, 256, 256)).float()
    pred = torch.rand(1, 256, 256)
    
    # Test single visualization
    fig = visualize_predictions(img, img, mask, pred, save_path="results/test_vis.png")
    print("✓ Single visualization saved to results/test_vis.png")
    
    # Test training curves
    history = {
        'train_loss': [0.5, 0.4, 0.3, 0.25, 0.2],
        'val_loss': [0.55, 0.45, 0.35, 0.3, 0.28],
        'val_f1': [0.3, 0.5, 0.6, 0.65, 0.7],
        'val_iou': [0.2, 0.35, 0.45, 0.5, 0.55],
        'val_precision': [0.4, 0.55, 0.65, 0.7, 0.75],
        'val_recall': [0.25, 0.45, 0.55, 0.6, 0.65],
    }
    plot_training_curves(history, save_path="results/test_curves.png")
    print("✓ Training curves saved to results/test_curves.png")
