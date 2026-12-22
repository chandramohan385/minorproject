"""
LEVIR-CD Dataset Download Script.

Downloads and extracts the LEVIR-CD dataset for change detection training.
The dataset contains 637 pairs of 1024×1024 satellite images with binary
change labels focusing on building changes.

Usage:
    python download_dataset.py
    python download_dataset.py --output data/LEVIR-CD
"""

import os
import sys
import zipfile
import argparse
import shutil
from pathlib import Path

try:
    import gdown
except ImportError:
    print("Installing gdown...")
    os.system(f"{sys.executable} -m pip install gdown")
    import gdown

try:
    import requests
    from tqdm import tqdm
except ImportError:
    print("Installing required packages...")
    os.system(f"{sys.executable} -m pip install requests tqdm")
    import requests
    from tqdm import tqdm


# LEVIR-CD download configuration
# The dataset can be downloaded from multiple sources
DATASET_SOURCES = {
    "google_drive": {
        "url": "https://drive.google.com/uc?id=1RUBC0VSMOJm8ac-W0OPbWPDDfIlMxbGi",
        "filename": "LEVIR-CD.zip",
    },
    "alternative": {
        "description": "If Google Drive fails, download manually from:",
        "url": "https://justchenhao.github.io/LEVIR/",
    },
}


def download_from_gdrive(url, output_path):
    """Download file from Google Drive using gdown."""
    print(f"\nDownloading LEVIR-CD dataset from Google Drive...")
    print(f"Output: {output_path}")
    print("This may take a while (~2GB)...\n")
    
    try:
        gdown.download(url, output_path, quiet=False)
        return True
    except Exception as e:
        print(f"Google Drive download failed: {e}")
        return False


def extract_dataset(zip_path, extract_dir):
    """Extract the downloaded ZIP file."""
    print(f"\nExtracting dataset to {extract_dir}...")
    
    os.makedirs(extract_dir, exist_ok=True)
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        total = len(zip_ref.namelist())
        for i, file in enumerate(zip_ref.namelist()):
            zip_ref.extract(file, extract_dir)
            if (i + 1) % 100 == 0 or (i + 1) == total:
                print(f"  Extracted {i+1}/{total} files", end='\r')
    
    print(f"\n  ✓ Extraction complete!")


def verify_dataset(dataset_dir):
    """Verify the dataset structure is correct."""
    print(f"\nVerifying dataset at: {dataset_dir}")
    
    required_dirs = [
        "train/A", "train/B", "train/label",
        "val/A", "val/B", "val/label",
        "test/A", "test/B", "test/label",
    ]
    
    all_ok = True
    for subdir in required_dirs:
        full_path = os.path.join(dataset_dir, subdir)
        if os.path.isdir(full_path):
            count = len([f for f in os.listdir(full_path) 
                        if f.lower().endswith(('.png', '.jpg', '.tif', '.bmp'))])
            print(f"  ✓ {subdir}: {count} images")
        else:
            print(f"  ✗ {subdir}: NOT FOUND")
            all_ok = False
    
    return all_ok


def create_sample_dataset(dataset_dir, num_samples=5):
    """
    Create a tiny sample dataset for testing when the full dataset 
    is not available.
    
    Creates synthetic image pairs with random changes for pipeline testing.
    """
    print(f"\nCreating sample dataset at {dataset_dir} ({num_samples} pairs)...")
    
    import numpy as np
    from PIL import Image
    
    splits = ['train', 'val', 'test']
    split_counts = {
        'train': max(num_samples, 3),
        'val': max(num_samples // 2, 2),
        'test': max(num_samples // 2, 2),
    }
    
    for split in splits:
        for subdir in ['A', 'B', 'label']:
            os.makedirs(os.path.join(dataset_dir, split, subdir), exist_ok=True)
        
        for i in range(split_counts[split]):
            # Create a synthetic image pair
            size = 256  # Use smaller size for sample
            
            # Base image (simulated urban area)
            base = np.random.randint(100, 200, (size, size, 3), dtype=np.uint8)
            
            # Add some "building" structures
            for _ in range(np.random.randint(3, 8)):
                x = np.random.randint(0, size - 40)
                y = np.random.randint(0, size - 40)
                w = np.random.randint(15, 40)
                h = np.random.randint(15, 40)
                color = np.random.randint(50, 150, 3, dtype=np.uint8)
                base[y:y+h, x:x+w] = color
            
            # Image A (before)
            img_a = base.copy()
            
            # Image B (after) - add some changes
            img_b = base.copy()
            # Add random brightness variation
            img_b = np.clip(img_b.astype(np.int16) + np.random.randint(-20, 20), 0, 255).astype(np.uint8)
            
            # Create change label
            label = np.zeros((size, size), dtype=np.uint8)
            
            # Add some changed regions
            n_changes = np.random.randint(1, 4)
            for _ in range(n_changes):
                cx = np.random.randint(20, size - 20)
                cy = np.random.randint(20, size - 20)
                cw = np.random.randint(10, 30)
                ch = np.random.randint(10, 30)
                
                # Change in img_b
                new_color = np.random.randint(50, 255, 3, dtype=np.uint8)
                img_b[cy:cy+ch, cx:cx+cw] = new_color
                label[cy:cy+ch, cx:cx+cw] = 255
            
            # Save
            filename = f"sample_{i:04d}.png"
            Image.fromarray(img_a).save(os.path.join(dataset_dir, split, 'A', filename))
            Image.fromarray(img_b).save(os.path.join(dataset_dir, split, 'B', filename))
            Image.fromarray(label).save(os.path.join(dataset_dir, split, 'label', filename))
    
    print(f"  ✓ Sample dataset created!")
    print(f"    Train: {split_counts['train']} pairs")
    print(f"    Val:   {split_counts['val']} pairs")
    print(f"    Test:  {split_counts['test']} pairs")
    print(f"\n  Note: This is a synthetic sample dataset for testing only.")
    print(f"  For real training, download the full LEVIR-CD dataset.")


def main():
    parser = argparse.ArgumentParser(description="Download LEVIR-CD Dataset")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory for dataset")
    parser.add_argument("--sample", action="store_true",
                        help="Create a small sample dataset for testing")
    parser.add_argument("--sample_size", type=int, default=10,
                        help="Number of sample pairs to create")
    args = parser.parse_args()
    
    # Determine output directory
    project_root = os.path.dirname(os.path.abspath(__file__))
    if args.output:
        dataset_dir = args.output
    else:
        dataset_dir = os.path.join(project_root, "data", "LEVIR-CD")
    
    print("=" * 60)
    print("  LEVIR-CD Dataset Setup")
    print("=" * 60)
    
    # Check if dataset already exists
    if os.path.isdir(dataset_dir) and verify_dataset(dataset_dir):
        print("\n✓ Dataset already exists and is valid!")
        return
    
    # Create sample dataset if requested
    if args.sample:
        create_sample_dataset(dataset_dir, num_samples=args.sample_size)
        verify_dataset(dataset_dir)
        return
    
    # Download full dataset
    data_root = os.path.dirname(dataset_dir)
    os.makedirs(data_root, exist_ok=True)
    
    zip_path = os.path.join(data_root, "LEVIR-CD.zip")
    
    # Try Google Drive download
    source = DATASET_SOURCES["google_drive"]
    success = download_from_gdrive(source["url"], zip_path)
    
    if success and os.path.isfile(zip_path):
        # Extract
        extract_dataset(zip_path, data_root)
        
        # Verify
        if verify_dataset(dataset_dir):
            print("\n✓ Dataset downloaded and verified successfully!")
            
            # Cleanup zip
            cleanup = input("\nDelete zip file to save space? (y/n): ").lower().strip()
            if cleanup == 'y':
                os.remove(zip_path)
                print("Zip file deleted.")
        else:
            # Try to find the extracted directory
            print("\nDataset structure not as expected. Checking for nested directories...")
            for root, dirs, files in os.walk(data_root):
                if 'train' in dirs and 'val' in dirs and 'test' in dirs:
                    if root != dataset_dir:
                        print(f"Found dataset at: {root}")
                        if root != dataset_dir:
                            shutil.move(root, dataset_dir)
                            print(f"Moved to: {dataset_dir}")
                    break
            
            verify_dataset(dataset_dir)
    else:
        print("\n" + "=" * 60)
        print("  Automatic download failed!")
        print("=" * 60)
        print(f"\nPlease download LEVIR-CD manually:")
        print(f"  1. Visit: {DATASET_SOURCES['alternative']['url']}")
        print(f"  2. Download the LEVIR-CD dataset")
        print(f"  3. Extract to: {dataset_dir}")
        print(f"  4. Ensure the structure is:")
        print(f"     {dataset_dir}/")
        print(f"       train/A/  train/B/  train/label/")
        print(f"       val/A/    val/B/    val/label/")
        print(f"       test/A/   test/B/   test/label/")
        
        # Offer to create sample dataset
        create_sample = input("\nCreate a sample dataset for testing instead? (y/n): ").lower().strip()
        if create_sample == 'y':
            create_sample_dataset(dataset_dir)


if __name__ == "__main__":
    main()
