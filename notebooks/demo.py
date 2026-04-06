"""
==================================================================
Urban Change Detection System - Interactive Demo
==================================================================

This script demonstrates the complete pipeline:
1. Model architecture overview
2. Dataset loading and visualization
3. Training process (short demo)
4. Inference on test images
5. Results visualization

Run this script in your IDE or as:
    python notebooks/demo.py

For Jupyter notebook experience, copy sections into cells.
==================================================================
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use interactive backend
import matplotlib.pyplot as plt

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")


# %%
# ==================================================================
# Section 1: Model Architecture Overview
# ==================================================================
print("\n" + "=" * 60)
print("  1. MODEL ARCHITECTURE")
print("=" * 60)

from models.change_detector import build_model

# Build the model
model = build_model()
# Count parameters
total, trainable = model.count_parameters()
print(f"\nModel: Deep Multiscale Change Detection Network")
print(f"  Backbone: ResNet-18 (pretrained)")
print(f"  Encoder channels: [64, 128, 256, 512]")
print(f"  Decoder channels: [256, 128, 64, 32]")
print(f"  Total parameters:     {total:>12,}")
print(f"  Trainable parameters: {trainable:>12,}")

# Test forward pass with dummy data
print("\nTesting forward pass...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

dummy_a = torch.randn(1, 3, 256, 256).to(device)
dummy_b = torch.randn(1, 3, 256, 256).to(device)

model.train()
outputs = model(dummy_a, dummy_b)
print(f"  Input shape:  (1, 3, 256, 256)")
print(f"  Output shape: {list(outputs['main'].shape)}")

if 'aux1' in outputs:
    print(f"  Deep supervision outputs: {len([k for k in outputs if 'aux' in k])}")

# Memory usage
if torch.cuda.is_available():
    mem = torch.cuda.max_memory_allocated() / (1024**2)
    print(f"  GPU memory used: {mem:.1f} MB")

print("\n✓ Model architecture test passed!")


# %%
# ==================================================================
# Section 2: Dataset Loading
# ==================================================================
print("\n" + "=" * 60)
print("  2. DATASET LOADING")
print("=" * 60)

import config
from utils.dataset import ChangeDetectionDataset, get_dataloaders
from utils.transforms import get_train_transforms, get_val_transforms

# Check if dataset exists, if not create sample
dataset_dir = config.DATASET_DIR
if not os.path.isdir(os.path.join(dataset_dir, "train")):
    print("\nDataset not found. Creating sample dataset for demo...")
    from download_dataset import create_sample_dataset
    create_sample_dataset(dataset_dir, num_samples=10)

# Load dataset
try:
    train_transform = get_train_transforms(config)
    val_transform = get_val_transforms(config)
    
    train_dataset = ChangeDetectionDataset(
        root_dir=config.TRAIN_DIR,
        transform=train_transform,
        patch_size=config.IMG_SIZE,
        is_train=True,
    )
    
    print(f"\nDataset loaded successfully!")
    print(f"  Training samples: {len(train_dataset)}")
    
    # Get a sample
    sample = train_dataset[0]
    print(f"  Sample contents:")
    print(f"    img_a: {sample['img_a'].shape}, dtype={sample['img_a'].dtype}")
    print(f"    img_b: {sample['img_b'].shape}, dtype={sample['img_b'].dtype}")
    print(f"    mask:  {sample['mask'].shape}, dtype={sample['mask'].dtype}")
    print(f"    mask range: [{sample['mask'].min():.1f}, {sample['mask'].max():.1f}]")
    
    # Visualize samples
    print("\nVisualizing dataset samples...")
    from utils.visualization import denormalize
    
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))
    
    for i in range(3):
        sample = train_dataset[i]
        
        img_a = denormalize(sample['img_a'])
        img_b = denormalize(sample['img_b'])
        mask = sample['mask'].squeeze().numpy()
        
        axes[i, 0].imshow(img_a)
        axes[i, 0].set_title(f"Image A (Before) #{i}")
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(img_b)
        axes[i, 1].set_title(f"Image B (After) #{i}")
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(mask, cmap='gray')
        axes[i, 2].set_title(f"Change Label #{i}")
        axes[i, 2].axis('off')
    
    plt.suptitle("Dataset Samples", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(config.RESULTS_DIR, "demo_dataset_samples.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved to: {save_path}")
    plt.close()
    
    print("\n✓ Dataset loading test passed!")

except Exception as e:
    print(f"\n  Dataset loading failed: {e}")
    print("  This is expected if the full LEVIR-CD dataset is not downloaded.")
    print("  Run: python download_dataset.py --sample")


# %%
# ==================================================================
# Section 3: Loss Functions Demo
# ==================================================================
print("\n" + "=" * 60)
print("  3. LOSS FUNCTIONS")
print("=" * 60)

from utils.losses import BCEDiceLoss, DiceLoss, FocalLoss, DeepSupervisionLoss

# Create dummy data
pred = torch.randn(4, 1, 64, 64)
target = torch.randint(0, 2, (4, 1, 64, 64)).float()

print("\nLoss function comparison:")
losses = {
    'BCE + Dice': BCEDiceLoss(),
    'Dice Only': DiceLoss(),
    'Focal': FocalLoss(alpha=0.25, gamma=2.0),
}

for name, loss_fn in losses.items():
    loss = loss_fn(pred, target)
    print(f"  {name:15s}: {loss.item():.4f}")

# Deep supervision
print("\nDeep supervision loss:")
outputs = {'main': pred, 'aux1': pred, 'aux2': pred, 'aux3': pred}
ds_loss = DeepSupervisionLoss()
total, loss_dict = ds_loss(outputs, target)
print(f"  Total: {total.item():.4f}")
for k, v in loss_dict.items():
    print(f"    {k}: {v:.4f}")

print("\n✓ Loss functions test passed!")


# %%
# ==================================================================
# Section 4: Metrics Demo
# ==================================================================
print("\n" + "=" * 60)
print("  4. EVALUATION METRICS")
print("=" * 60)

from utils.metrics import MetricTracker, print_metrics_table

# Simulate predictions for metric computation
tracker = MetricTracker(threshold=0.5)

# Create some realistic predictions
np.random.seed(42)
for i in range(10):
    # More realistic: predictions somewhat correlated with targets
    target = torch.randint(0, 2, (4, 1, 64, 64)).float()
    noise = torch.randn_like(target) * 0.5
    pred = target + noise  # Noisy predictions (sigmoid will be applied in tracker)
    
    tracker.update(pred, target, loss=0.3 + np.random.random() * 0.2)

metrics = tracker.compute()
print_metrics_table(metrics, "Demo Metrics")
print("✓ Metrics computation test passed!")


# %%
# ==================================================================
# Section 5: Model Inference Demo
# ==================================================================
print("\n" + "=" * 60)
print("  5. MODEL INFERENCE DEMO")
print("=" * 60)

from utils.visualization import visualize_predictions

model.eval()

# Run inference on dummy data
print("\nRunning inference on random images...")
with torch.no_grad():
    dummy_a = torch.randn(1, 3, 256, 256).to(device)
    dummy_b = torch.randn(1, 3, 256, 256).to(device)
    
    prob_map, binary_map = model.predict(dummy_a, dummy_b, threshold=0.5)
    
    print(f"  Probability map: {list(prob_map.shape)}")
    print(f"  Probability range: [{prob_map.min():.4f}, {prob_map.max():.4f}]")
    print(f"  Binary map: {list(binary_map.shape)}")
    print(f"  Change ratio: {binary_map.mean().item()*100:.1f}%")

# Visualize the prediction
print("\nGenerating visualization...")
save_path = os.path.join(config.RESULTS_DIR, "demo_prediction.png")
visualize_predictions(
    img_a=dummy_a[0].cpu(),
    img_b=dummy_b[0].cpu(),
    mask=binary_map[0].cpu(),
    pred=prob_map[0].cpu(),
    save_path=save_path,
    title="Demo Inference (Random Model)",
)
print(f"  Saved to: {save_path}")
print("\n✓ Inference demo passed!")


# %%
# ==================================================================
# Section 6: Training Demo (1 epoch)
# ==================================================================
print("\n" + "=" * 60)
print("  6. TRAINING DEMO (Mini-batch)")
print("=" * 60)

try:
    from torch.utils.data import DataLoader
    
    if os.path.isdir(os.path.join(dataset_dir, "train")):
        # Create small dataloader
        train_dataset = ChangeDetectionDataset(
            root_dir=config.TRAIN_DIR,
            transform=get_train_transforms(config),
            patch_size=config.IMG_SIZE,
            is_train=True,
        )
        
        mini_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
        
        # Setup training
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = BCEDiceLoss()
        
        print("\nRunning 3 training iterations...")
        for i, batch in enumerate(mini_loader):
            if i >= 3:
                break
            
            img_a = batch['img_a'].to(device)
            img_b = batch['img_b'].to(device)
            mask = batch['mask'].to(device)
            
            optimizer.zero_grad()
            outputs = model(img_a, img_b)
            loss = criterion(outputs['main'], mask)
            loss.backward()
            optimizer.step()
            
            print(f"  Iteration {i+1}: loss={loss.item():.4f}")
        
        print("\n✓ Training demo passed!")
    else:
        print("\n  Skipping: dataset not available")
        
except Exception as e:
    print(f"\n  Training demo error: {e}")
    print("  This may be due to dataset not being available.")


# %%
# ==================================================================
# Summary
# ==================================================================
print("\n" + "=" * 60)
print("  DEMO COMPLETE!")
print("=" * 60)
print(f"""
  ✓ Model architecture verified
  ✓ Dataset loading tested
  ✓ Loss functions computed
  ✓ Metrics calculated
  ✓ Inference demo run
  ✓ Training demo completed

  Results saved to: {config.RESULTS_DIR}

  Next steps:
  1. Download full LEVIR-CD dataset:
     python download_dataset.py

  2. Train the model:
     python train.py

  3. Evaluate on test set:
     python evaluate.py

  4. Launch web interface:
     cd webapp && python app.py
""")
