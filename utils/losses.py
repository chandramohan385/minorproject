"""
Loss Functions for Change Detection.

Provides hybrid loss functions that combine pixel-level classification (BCE)
with region-level overlap (Dice) to handle the severe class imbalance
typical in change detection (much more "no-change" than "change" pixels).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Dice Loss for binary segmentation.
    
    Measures overlap between predicted and ground truth change masks.
    Naturally handles class imbalance by focusing on the foreground class.
    
    Args:
        smooth (float): Smoothing factor to avoid division by zero.
    """
    
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        """
        Args:
            pred (Tensor): Raw logits (B, 1, H, W) - before sigmoid.
            target (Tensor): Binary ground truth (B, 1, H, W).
            
        Returns:
            Tensor: Dice loss (scalar).
        """
        pred = torch.sigmoid(pred)
        
        # Flatten to (B, -1)
        pred_flat = pred.view(pred.shape[0], -1)
        target_flat = target.view(target.shape[0], -1)
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss for handling extreme class imbalance.
    
    Down-weights easy negatives (no-change pixels) and focuses
    learning on hard positives (change pixels).
    
    Args:
        alpha (float): Weighting factor for positive class.
        gamma (float): Focusing parameter (higher = more focus on hard examples).
    """
    
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Args:
            pred (Tensor): Raw logits (B, 1, H, W).
            target (Tensor): Binary ground truth (B, 1, H, W).
            
        Returns:
            Tensor: Focal loss (scalar).
        """
        bce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        
        prob = torch.sigmoid(pred)
        pt = prob * target + (1 - prob) * (1 - target)
        
        alpha_factor = self.alpha * target + (1 - self.alpha) * (1 - target)
        focal_weight = alpha_factor * (1 - pt) ** self.gamma
        
        focal_loss = focal_weight * bce_loss
        
        return focal_loss.mean()


class BCEDiceLoss(nn.Module):
    """
    Combined BCE + Dice Loss.
    
    Combines pixel-level Binary Cross-Entropy with region-level Dice loss
    for balanced training. BCE provides stable gradients while Dice
    focuses on the overlap quality.
    
    Args:
        bce_weight (float): Weight for BCE component.
        dice_weight (float): Weight for Dice component.
        smooth (float): Dice loss smoothing factor.
    """
    
    def __init__(self, bce_weight=0.5, dice_weight=0.5, smooth=1.0):
        super(BCEDiceLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss(smooth=smooth)
    
    def forward(self, pred, target):
        """
        Args:
            pred (Tensor): Raw logits (B, 1, H, W).
            target (Tensor): Binary ground truth (B, 1, H, W).
            
        Returns:
            Tensor: Combined loss (scalar).
        """
        bce = self.bce_loss(pred, target)
        dice = self.dice_loss(pred, target)
        
        return self.bce_weight * bce + self.dice_weight * dice


class DeepSupervisionLoss(nn.Module):
    """
    Loss with deep supervision support.
    
    Computes the loss at multiple decoder stages with decreasing weights
    for auxiliary outputs. This provides better gradient flow and
    regularization during training.
    
    Args:
        base_loss (nn.Module): Base loss function (e.g., BCEDiceLoss).
        aux_weights (list[float]): Weights for auxiliary losses.
            Default: [0.4, 0.3, 0.2] for aux1, aux2, aux3.
    """
    
    def __init__(self, base_loss=None, aux_weights=[0.4, 0.3, 0.2]):
        super(DeepSupervisionLoss, self).__init__()
        
        if base_loss is None:
            base_loss = BCEDiceLoss()
        
        self.base_loss = base_loss
        self.aux_weights = aux_weights
    
    def forward(self, outputs, target):
        """
        Args:
            outputs (dict): Model outputs with 'main' and optional 'aux' keys.
            target (Tensor): Binary ground truth (B, 1, H, W).
            
        Returns:
            tuple: (total_loss, loss_dict) where loss_dict has individual losses.
        """
        # Main loss
        main_loss = self.base_loss(outputs['main'], target)
        total_loss = main_loss
        
        loss_dict = {'main': main_loss.item()}
        
        # Auxiliary losses (if present, only during training)
        aux_keys = ['aux1', 'aux2', 'aux3']
        for i, key in enumerate(aux_keys):
            if key in outputs:
                aux_loss = self.base_loss(outputs[key], target)
                weight = self.aux_weights[i] if i < len(self.aux_weights) else 0.1
                total_loss = total_loss + weight * aux_loss
                loss_dict[key] = aux_loss.item()
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict


def get_loss_function(config):
    """
    Build loss function from config.
    
    Args:
        config: Configuration module.
        
    Returns:
        nn.Module: Loss function.
    """
    if config.LOSS_FN == "bce":
        base_loss = nn.BCEWithLogitsLoss()
    elif config.LOSS_FN == "dice":
        base_loss = DiceLoss()
    elif config.LOSS_FN == "bce_dice":
        base_loss = BCEDiceLoss(
            bce_weight=config.BCE_WEIGHT,
            dice_weight=config.DICE_WEIGHT,
        )
    elif config.LOSS_FN == "focal":
        base_loss = FocalLoss(
            alpha=config.FOCAL_ALPHA,
            gamma=config.FOCAL_GAMMA,
        )
    else:
        raise ValueError(f"Unknown loss function: {config.LOSS_FN}")
    
    if config.DEEP_SUPERVISION:
        return DeepSupervisionLoss(base_loss=base_loss)
    
    return base_loss


if __name__ == "__main__":
    # Test losses
    pred = torch.randn(4, 1, 256, 256)
    target = torch.randint(0, 2, (4, 1, 256, 256)).float()
    
    print("Testing loss functions:")
    
    # BCE + Dice
    loss_fn = BCEDiceLoss()
    loss = loss_fn(pred, target)
    print(f"  BCEDice Loss: {loss.item():.4f}")
    
    # Dice only
    loss_fn = DiceLoss()
    loss = loss_fn(pred, target)
    print(f"  Dice Loss:    {loss.item():.4f}")
    
    # Focal
    loss_fn = FocalLoss()
    loss = loss_fn(pred, target)
    print(f"  Focal Loss:   {loss.item():.4f}")
    
    # Deep supervision
    outputs = {
        'main': pred,
        'aux1': pred,
        'aux2': pred,
        'aux3': pred,
    }
    ds_loss = DeepSupervisionLoss()
    total, loss_dict = ds_loss(outputs, target)
    print(f"\n  Deep Supervision Total: {total.item():.4f}")
    for k, v in loss_dict.items():
        print(f"    {k}: {v:.4f}")
    
    print("\n✓ All losses computed successfully!")
