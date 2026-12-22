"""
Single Image Pair Inference Script.

Takes two images (before and after) and produces a change detection map.

Usage:
    python predict.py --img_a path/to/before.png --img_b path/to/after.png
    python predict.py --img_a before.png --img_b after.png --output result.png
    python predict.py --img_a before.png --img_b after.png --checkpoint checkpoints/best_model.pth
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image

import torch
from torch.cuda.amp import autocast

import config
from models.change_detector import build_model
from utils.transforms import get_inference_transforms
from utils.visualization import visualize_predictions, denormalize, create_change_map_overlay


def parse_args():
    parser = argparse.ArgumentParser(description="Predict changes between two images")
    parser.add_argument("--img_a", type=str, required=True, help="Path to pre-change image")
    parser.add_argument("--img_b", type=str, required=True, help="Path to post-change image")
    parser.add_argument("--output", type=str, default=None, help="Output path for change map")
    parser.add_argument("--checkpoint", type=str, default=None, help="Model checkpoint path")
    parser.add_argument("--threshold", type=float, default=0.5, help="Prediction threshold")
    parser.add_argument("--overlay", action="store_true", help="Also save overlay visualization")
    return parser.parse_args()


def load_model(checkpoint_path, device):
    """Load trained model from checkpoint."""
    model = build_model(config)
    
    if os.path.isfile(checkpoint_path):
        print(f"Loading model from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'N/A')
        f1 = checkpoint.get('metrics', {}).get('f1', 'N/A')
        print(f"Model from epoch {epoch}, val F1: {f1}")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Using randomly initialized model!")
    
    model = model.to(device)
    model.eval()
    return model


def predict_single(model, img_a_path, img_b_path, device, threshold=0.5):
    """
    Run inference on a single image pair.
    
    Args:
        model: Trained model.
        img_a_path: Path to pre-change image.
        img_b_path: Path to post-change image.
        device: Device.
        threshold: Prediction threshold.
        
    Returns:
        tuple: (img_a_tensor, img_b_tensor, prob_map, binary_map)
    """
    transform = get_inference_transforms(config)
    
    # Load images
    img_a = np.array(Image.open(img_a_path).convert('RGB'))
    img_b = np.array(Image.open(img_b_path).convert('RGB'))
    
    print(f"Image A size: {img_a.shape}")
    print(f"Image B size: {img_b.shape}")
    
    # Apply transforms
    transformed = transform(image=img_a, image2=img_b)
    img_a_tensor = transformed['image'].unsqueeze(0).to(device)
    img_b_tensor = transformed['image2'].unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        with autocast(enabled=config.USE_AMP and device.type == 'cuda'):
            outputs = model(img_a_tensor, img_b_tensor)
    
    prob_map = torch.sigmoid(outputs['main'])
    binary_map = (prob_map > threshold).float()
    
    return img_a_tensor[0].cpu(), img_b_tensor[0].cpu(), prob_map[0].cpu(), binary_map[0].cpu()


def main():
    args = parse_args()
    
    # Validate inputs
    if not os.path.isfile(args.img_a):
        print(f"Error: Image A not found: {args.img_a}")
        sys.exit(1)
    if not os.path.isfile(args.img_b):
        print(f"Error: Image B not found: {args.img_b}")
        sys.exit(1)
    
    device = config.DEVICE
    
    # Find checkpoint
    checkpoint_path = args.checkpoint
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
    
    print("=" * 60)
    print("  Urban Change Detection - Prediction")
    print("=" * 60)
    print(f"  Image A: {args.img_a}")
    print(f"  Image B: {args.img_b}")
    print(f"  Device: {device}")
    print(f"  Threshold: {args.threshold}")
    
    # Load model
    model = load_model(checkpoint_path, device)
    
    # Run prediction
    print("\nRunning inference...")
    img_a, img_b, prob_map, binary_map = predict_single(
        model, args.img_a, args.img_b, device, args.threshold
    )
    
    # Compute change statistics
    change_pixels = binary_map.sum().item()
    total_pixels = binary_map.numel()
    change_ratio = change_pixels / total_pixels * 100
    
    print(f"\nResults:")
    print(f"  Changed pixels: {int(change_pixels):,} / {total_pixels:,} ({change_ratio:.2f}%)")
    print(f"  Probability range: [{prob_map.min():.4f}, {prob_map.max():.4f}]")
    
    # Save output
    output_path = args.output
    if output_path is None:
        base_name = os.path.splitext(os.path.basename(args.img_a))[0]
        output_path = os.path.join(config.RESULTS_DIR, f"prediction_{base_name}.png")
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    
    # Save visualization
    visualize_predictions(
        img_a=img_a,
        img_b=img_b,
        mask=binary_map,  # Use prediction as "mask" since we don't have GT
        pred=binary_map,
        save_path=output_path,
        title=f"Change Detection Result (Threshold={args.threshold})",
    )
    print(f"\nVisualization saved to: {output_path}")
    
    # Save binary change map
    change_map_path = output_path.replace('.png', '_change_map.png')
    change_img = Image.fromarray((binary_map.squeeze().numpy() * 255).astype(np.uint8))
    change_img.save(change_map_path)
    print(f"Binary change map saved to: {change_map_path}")
    
    # Save overlay (optional)
    if args.overlay:
        img_b_np = denormalize(img_b)
        overlay = create_change_map_overlay(img_b_np, binary_map.squeeze().numpy())
        overlay_path = output_path.replace('.png', '_overlay.png')
        overlay_img = Image.fromarray((overlay * 255).astype(np.uint8))
        overlay_img.save(overlay_path)
        print(f"Overlay saved to: {overlay_path}")
    
    # Save probability map
    prob_path = output_path.replace('.png', '_probability.png')
    prob_img = Image.fromarray((prob_map.squeeze().numpy() * 255).astype(np.uint8))
    prob_img.save(prob_path)
    print(f"Probability map saved to: {prob_path}")


if __name__ == "__main__":
    main()
