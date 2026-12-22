"""
Evaluation Metrics for Change Detection.

Computes pixel-level metrics for binary change detection:
- Precision: How many predicted changes are actual changes
- Recall: How many actual changes were detected
- F1 Score: Harmonic mean of Precision and Recall
- IoU (Jaccard): Intersection over Union for the change class
- Overall Accuracy: Percentage of correctly classified pixels
- Kappa: Cohen's Kappa coefficient
"""

import numpy as np
import torch


class MetricTracker:
    """
    Tracks and computes change detection metrics across batches.
    
    Accumulates True Positives, False Positives, True Negatives,
    and False Negatives across batches, then computes summary metrics.
    
    Usage:
        tracker = MetricTracker()
        for batch in dataloader:
            tracker.update(predictions, targets)
        metrics = tracker.compute()
    """
    
    def __init__(self, threshold=0.5):
        """
        Args:
            threshold (float): Probability threshold for binary prediction.
        """
        self.threshold = threshold
        self.reset()
    
    def reset(self):
        """Reset all accumulated counters."""
        self.tp = 0  # True Positives
        self.fp = 0  # False Positives
        self.tn = 0  # True Negatives
        self.fn = 0  # False Negatives
        self.total_loss = 0.0
        self.num_batches = 0
    
    def update(self, pred, target, loss=None):
        """
        Update metrics with a new batch of predictions.
        
        Args:
            pred (Tensor): Raw logits or probabilities (B, 1, H, W).
            target (Tensor): Binary ground truth (B, 1, H, W).
            loss (float, optional): Loss value for this batch.
        """
        with torch.no_grad():
            # Apply sigmoid if needed (detect if logits)
            if pred.min() < 0 or pred.max() > 1:
                pred = torch.sigmoid(pred)
            
            # Binarize predictions
            pred_binary = (pred > self.threshold).float()
            
            # Flatten
            pred_flat = pred_binary.view(-1)
            target_flat = target.view(-1)
            
            # Compute confusion matrix components
            self.tp += ((pred_flat == 1) & (target_flat == 1)).sum().item()
            self.fp += ((pred_flat == 1) & (target_flat == 0)).sum().item()
            self.tn += ((pred_flat == 0) & (target_flat == 0)).sum().item()
            self.fn += ((pred_flat == 0) & (target_flat == 1)).sum().item()
            
            if loss is not None:
                self.total_loss += loss
                self.num_batches += 1
    
    def compute(self):
        """
        Compute all metrics from accumulated counts.
        
        Returns:
            dict: {
                'precision': float,
                'recall': float,
                'f1': float,
                'iou': float,
                'oa': float (overall accuracy),
                'kappa': float,
                'avg_loss': float,
            }
        """
        eps = 1e-8  # Prevent division by zero
        
        tp, fp, tn, fn = self.tp, self.fp, self.tn, self.fn
        total = tp + fp + tn + fn
        
        # Precision: TP / (TP + FP)
        precision = tp / (tp + fp + eps)
        
        # Recall (Sensitivity): TP / (TP + FN)
        recall = tp / (tp + fn + eps)
        
        # F1 Score: Harmonic mean of Precision and Recall
        f1 = 2 * precision * recall / (precision + recall + eps)
        
        # IoU (Jaccard Index): TP / (TP + FP + FN)
        iou = tp / (tp + fp + fn + eps)
        
        # Overall Accuracy: (TP + TN) / Total
        oa = (tp + tn) / (total + eps)
        
        # Cohen's Kappa
        p_o = oa  # Observed agreement
        p_e = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (total * total + eps)
        kappa = (p_o - p_e) / (1 - p_e + eps)
        
        # Average loss
        avg_loss = self.total_loss / max(self.num_batches, 1)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'iou': iou,
            'oa': oa,
            'kappa': kappa,
            'avg_loss': avg_loss,
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn,
        }
    
    def __str__(self):
        """Pretty-print current metrics."""
        metrics = self.compute()
        return (
            f"F1={metrics['f1']:.4f} | "
            f"IoU={metrics['iou']:.4f} | "
            f"Pre={metrics['precision']:.4f} | "
            f"Rec={metrics['recall']:.4f} | "
            f"OA={metrics['oa']:.4f} | "
            f"Kappa={metrics['kappa']:.4f}"
        )


def print_metrics_table(metrics, title="Evaluation Results"):
    """
    Print metrics as a formatted table.
    
    Args:
        metrics (dict): Metrics dictionary from MetricTracker.compute().
        title (str): Table title.
    """
    print(f"\n{'='*50}")
    print(f"  {title}")
    print(f"{'='*50}")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*30}")
    
    display_metrics = [
        ('Precision', 'precision'),
        ('Recall', 'recall'),
        ('F1 Score', 'f1'),
        ('IoU (Jaccard)', 'iou'),
        ('Overall Accuracy', 'oa'),
        ('Kappa', 'kappa'),
    ]
    
    for name, key in display_metrics:
        if key in metrics:
            print(f"  {name:<20} {metrics[key]:>10.4f}")
    
    if 'avg_loss' in metrics and metrics['avg_loss'] > 0:
        print(f"  {'Average Loss':<20} {metrics['avg_loss']:>10.4f}")
    
    print(f"\n  Confusion Matrix:")
    print(f"    TP={metrics.get('tp', 0):>10,}  FP={metrics.get('fp', 0):>10,}")
    print(f"    FN={metrics.get('fn', 0):>10,}  TN={metrics.get('tn', 0):>10,}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    # Test metrics
    tracker = MetricTracker(threshold=0.5)
    
    # Simulate some predictions
    for _ in range(5):
        pred = torch.randn(4, 1, 64, 64)
        target = torch.randint(0, 2, (4, 1, 64, 64)).float()
        tracker.update(pred, target, loss=0.5)
    
    metrics = tracker.compute()
    print_metrics_table(metrics, "Test Metrics")
    print(f"String representation: {tracker}")
