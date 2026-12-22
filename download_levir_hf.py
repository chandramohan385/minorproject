"""
Download LEVIR-CD dataset from HuggingFace and prepare folder structure.

Downloads the LEVIR-CD+ dataset from HuggingFace, then organizes it into
the expected train/val/test folder structure with A/, B/, and label/ subdirs.
"""

import os
import sys
import shutil
import numpy as np
from pathlib import Path

# Add project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def download_and_prepare():
    """Download LEVIR-CD from HuggingFace and prepare directory structure."""
    
    project_root = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(project_root, "data", "LEVIR-CD")
    
    print("=" * 60)
    print("  LEVIR-CD Dataset Download (from HuggingFace)")
    print("=" * 60)
    
    # Check if already exists with real data (more than sample)
    train_a = os.path.join(dataset_dir, "train", "A")
    if os.path.isdir(train_a):
        count = len(os.listdir(train_a))
        if count > 20:  # Real dataset has 445+ training images
            print(f"\n✓ Dataset already exists with {count} training images!")
            return True
        else:
            print(f"\nFound only {count} images (sample dataset). Downloading real dataset...")
            shutil.rmtree(dataset_dir, ignore_errors=True)
    
    print("\nStep 1: Downloading from HuggingFace...")
    print("This may take 5-15 minutes depending on your internet speed (~2GB)...\n")
    
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
        from datasets import load_dataset
    except ImportError:
        print("Installing required packages...")
        os.system(f"{sys.executable} -m pip install datasets huggingface_hub pillow")
        from datasets import load_dataset
    
    try:
        # Try loading from HuggingFace datasets
        print("Loading LEVIR-CD dataset from HuggingFace...")
        dataset = load_dataset("blanchon/LEVIR_CDPlus", trust_remote_code=True)
        
        print(f"\nDataset loaded!")
        print(f"  Splits: {list(dataset.keys())}")
        for split in dataset.keys():
            print(f"  {split}: {len(dataset[split])} samples")
        
        # Create directory structure
        print("\nStep 2: Organizing into folder structure...")
        
        split_mapping = {
            'train': 'train',
            'validation': 'val',
            'test': 'test',
        }
        
        for hf_split, local_split in split_mapping.items():
            if hf_split not in dataset:
                continue
                
            split_data = dataset[hf_split]
            
            for subdir in ['A', 'B', 'label']:
                os.makedirs(os.path.join(dataset_dir, local_split, subdir), exist_ok=True)
            
            print(f"\n  Processing {hf_split} split ({len(split_data)} samples)...")
            
            for idx in range(len(split_data)):
                sample = split_data[idx]
                
                filename = f"{idx:04d}.png"
                
                # Save images - handle different column names
                if 'image_before' in sample:
                    img_a = sample['image_before']
                elif 'imageA' in sample:
                    img_a = sample['imageA']
                elif 'image1' in sample:
                    img_a = sample['image1']
                else:
                    # Try to find the right key
                    keys = list(sample.keys())
                    print(f"    Available keys: {keys}")
                    img_a = sample[keys[0]]
                
                if 'image_after' in sample:
                    img_b = sample['image_after']
                elif 'imageB' in sample:
                    img_b = sample['imageB']
                elif 'image2' in sample:
                    img_b = sample['image2']
                else:
                    keys = list(sample.keys())
                    img_b = sample[keys[1]]
                
                if 'label' in sample:
                    mask = sample['label']
                elif 'mask' in sample:
                    mask = sample['mask']
                else:
                    keys = list(sample.keys())
                    mask = sample[keys[2]]
                
                # Save as PIL images
                if hasattr(img_a, 'save'):
                    img_a.save(os.path.join(dataset_dir, local_split, 'A', filename))
                    img_b.save(os.path.join(dataset_dir, local_split, 'B', filename))
                    mask.save(os.path.join(dataset_dir, local_split, 'label', filename))
                else:
                    # numpy arrays
                    from PIL import Image
                    Image.fromarray(np.array(img_a)).save(
                        os.path.join(dataset_dir, local_split, 'A', filename))
                    Image.fromarray(np.array(img_b)).save(
                        os.path.join(dataset_dir, local_split, 'B', filename))
                    if isinstance(mask, (int, float)):
                        # Skip if mask is just a number
                        m = np.zeros((256, 256), dtype=np.uint8)
                        Image.fromarray(m).save(
                            os.path.join(dataset_dir, local_split, 'label', filename))
                    else:
                        Image.fromarray(np.array(mask)).save(
                            os.path.join(dataset_dir, local_split, 'label', filename))
                
                if (idx + 1) % 50 == 0:
                    print(f"    Saved {idx + 1}/{len(split_data)} images...")
            
            print(f"    ✓ {local_split}: {len(split_data)} image pairs saved")
        
        print("\n✓ Dataset downloaded and organized successfully!")
        return True
        
    except Exception as e:
        print(f"\nHuggingFace download failed: {e}")
        print("\nTrying alternative: Kaggle download...")
        return try_kaggle_download(dataset_dir)


def try_kaggle_download(dataset_dir):
    """Try downloading from Kaggle as fallback."""
    try:
        print("\nAttempting Kaggle download...")
        os.system(f"{sys.executable} -m pip install kaggle --quiet")
        
        import subprocess
        result = subprocess.run(
            [sys.executable, "-m", "kaggle", "datasets", "download", 
             "-d", "frankylin/levircd", "-p", "data/"],
            capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))
        )
        
        if result.returncode == 0:
            # Extract
            import zipfile
            zip_path = os.path.join("data", "levircd.zip")
            if os.path.exists(zip_path):
                with zipfile.ZipFile(zip_path, 'r') as z:
                    z.extractall("data/")
                print("✓ Downloaded from Kaggle!")
                return True
        
        print(f"Kaggle failed: {result.stderr}")
    except Exception as e:
        print(f"Kaggle failed: {e}")
    
    # Final fallback: manual instructions
    print("\n" + "=" * 60)
    print("  Manual Download Required")
    print("=" * 60)
    print(f"""
The automatic download failed. Please download manually:

Option 1: From the official website
  1. Visit: https://justchenhao.github.io/LEVIR/
  2. Download the LEVIR-CD dataset
  3. Extract to: {dataset_dir}

Option 2: From Kaggle  
  1. Visit: https://www.kaggle.com/datasets/frankylin/levircd
  2. Download and extract to: {dataset_dir}

required structure:
  {dataset_dir}/
    train/A/   train/B/   train/label/
    val/A/     val/B/     val/label/
    test/A/    test/B/    test/label/

After downloading, run training:
  python train.py
""")
    
    # Recreate sample dataset for now
    from download_dataset import create_sample_dataset
    create_sample_dataset(dataset_dir, num_samples=10)
    
    return False


def verify_dataset(dataset_dir):
    """Verify the dataset."""
    print(f"\nVerifying dataset at: {dataset_dir}")
    total = 0
    for split in ['train', 'val', 'test']:
        for subdir in ['A', 'B', 'label']:
            path = os.path.join(dataset_dir, split, subdir)
            if os.path.isdir(path):
                count = len([f for f in os.listdir(path) if f.endswith(('.png', '.jpg', '.tif'))])
                print(f"  ✓ {split}/{subdir}: {count} images")
                if subdir == 'A':
                    total += count
            else:
                print(f"  ✗ {split}/{subdir}: NOT FOUND")
    print(f"\n  Total image pairs: {total}")
    return total


if __name__ == "__main__":
    success = download_and_prepare()
    
    dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "LEVIR-CD")
    total = verify_dataset(dataset_dir)
    
    if total > 20:
        print("\n✓ Real dataset ready! You can now train with:")
        print("  python train.py")
    else:
        print("\n⚠ Only sample dataset available. See manual download instructions above.")
