"""
Custom PyTorch Dataset for LEVIR-CD Change Detection.

Handles loading bi-temporal image pairs and corresponding binary change labels
from the LEVIR-CD dataset. Supports patch cropping from the original 1024×1024
images to 256×256 patches for training.

Dataset Structure:
    LEVIR-CD/
        train/ (val/ test/)
            A/          ← Pre-change images (1024×1024)
            B/          ← Post-change images (1024×1024)
            label/      ← Binary change masks (1024×1024)
"""

import os
import glob
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader

from . import transforms as T


class ChangeDetectionDataset(Dataset):
    """
    PyTorch Dataset for change detection on LEVIR-CD.
    
    Loads image pairs (A, B) and corresponding binary change labels.
    Supports random patch cropping and synchronized augmentation.
    
    Args:
        root_dir (str): Path to the split directory (e.g., 'data/LEVIR-CD/train')
        transform (callable, optional): Albumentations transform pipeline.
        patch_size (int): Size of random patches to crop (0 = no cropping).
        is_train (bool): Whether this is for training (enables random cropping).
    """
    
    def __init__(self, root_dir, transform=None, patch_size=256, is_train=True):
        super().__init__()
        
        self.root_dir = root_dir
        self.transform = transform
        self.patch_size = patch_size
        self.is_train = is_train
        
        # Get image paths
        self.dir_a = os.path.join(root_dir, "A")
        self.dir_b = os.path.join(root_dir, "B")
        self.dir_label = os.path.join(root_dir, "label")
        
        # Find all images (support multiple formats)
        self.images = sorted(self._find_images(self.dir_a))
        
        if len(self.images) == 0:
            raise FileNotFoundError(
                f"No images found in {self.dir_a}. "
                f"Please check the dataset path and ensure LEVIR-CD is properly extracted."
            )
        
        print(f"[Dataset] Loaded {len(self.images)} image pairs from {root_dir}")
    
    def _find_images(self, directory):
        """Find all image files in a directory."""
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.bmp']
        files = []
        for ext in extensions:
            files.extend(glob.glob(os.path.join(directory, ext)))
        
        # Return just filenames (basenames)
        return [os.path.basename(f) for f in files]
    
    def __len__(self):
        return len(self.images)
    
    def _load_image(self, path):
        """Load an image as RGB numpy array."""
        img = Image.open(path).convert('RGB')
        return np.array(img)
    
    def _load_mask(self, path):
        """Load a binary mask as numpy array (0 or 1)."""
        mask = Image.open(path).convert('L')
        mask = np.array(mask)
        # Ensure binary (some labels might be 0/255, others 0/1)
        if mask.max() <= 1:
            mask = mask.astype(np.float32)
        else:
            mask = (mask > 127).astype(np.float32)
        return mask
    
    def _random_crop(self, img_a, img_b, mask):
        """Apply synchronized random crop to all three arrays."""
        h, w = img_a.shape[:2]
        
        if h < self.patch_size or w < self.patch_size:
            # If image is smaller than patch size, resize
            img_a = np.array(Image.fromarray(img_a).resize(
                (self.patch_size, self.patch_size), Image.BILINEAR))
            img_b = np.array(Image.fromarray(img_b).resize(
                (self.patch_size, self.patch_size), Image.BILINEAR))
            mask = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize(
                (self.patch_size, self.patch_size), Image.NEAREST)) / 255.0
            return img_a, img_b, mask
        
        top = random.randint(0, h - self.patch_size)
        left = random.randint(0, w - self.patch_size)
        
        img_a = img_a[top:top + self.patch_size, left:left + self.patch_size]
        img_b = img_b[top:top + self.patch_size, left:left + self.patch_size]
        mask = mask[top:top + self.patch_size, left:left + self.patch_size]
        
        return img_a, img_b, mask
    
    def _center_crop(self, img_a, img_b, mask):
        """Apply synchronized center crop to all three arrays."""
        h, w = img_a.shape[:2]
        
        if h < self.patch_size or w < self.patch_size:
            img_a = np.array(Image.fromarray(img_a).resize(
                (self.patch_size, self.patch_size), Image.BILINEAR))
            img_b = np.array(Image.fromarray(img_b).resize(
                (self.patch_size, self.patch_size), Image.BILINEAR))
            mask = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize(
                (self.patch_size, self.patch_size), Image.NEAREST)) / 255.0
            return img_a, img_b, mask
        
        top = (h - self.patch_size) // 2
        left = (w - self.patch_size) // 2
        
        img_a = img_a[top:top + self.patch_size, left:left + self.patch_size]
        img_b = img_b[top:top + self.patch_size, left:left + self.patch_size]
        mask = mask[top:top + self.patch_size, left:left + self.patch_size]
        
        return img_a, img_b, mask
    
    def __getitem__(self, idx):
        """
        Get a single sample.
        
        Returns:
            dict: {
                'img_a': Tensor (3, H, W) - Pre-change image,
                'img_b': Tensor (3, H, W) - Post-change image,
                'mask': Tensor (1, H, W) - Binary change mask,
                'filename': str - Image filename
            }
        """
        filename = self.images[idx]
        
        # Load images and mask
        img_a = self._load_image(os.path.join(self.dir_a, filename))
        img_b = self._load_image(os.path.join(self.dir_b, filename))
        mask = self._load_mask(os.path.join(self.dir_label, filename))
        
        # Crop patches
        if self.patch_size > 0:
            if self.is_train:
                img_a, img_b, mask = self._random_crop(img_a, img_b, mask)
            else:
                img_a, img_b, mask = self._center_crop(img_a, img_b, mask)
        
        # Apply augmentation transforms
        if self.transform is not None:
            transformed = self.transform(
                image=img_a,
                image2=img_b,
                mask=mask,
            )
            img_a = transformed['image']
            img_b = transformed['image2']
            mask = transformed['mask']
        else:
            # Default: just convert to tensor
            img_a = torch.from_numpy(img_a.transpose(2, 0, 1)).float() / 255.0
            img_b = torch.from_numpy(img_b.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).float()
        
        # Ensure mask has channel dimension
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        
        return {
            'img_a': img_a,
            'img_b': img_b,
            'mask': mask,
            'filename': filename,
        }


class PatchedDataset(Dataset):
    """
    Dataset that pre-generates non-overlapping patches from large images.
    
    Used for validation and testing where we want deterministic,
    complete coverage of each image.
    
    Args:
        root_dir (str): Path to the split directory.
        transform (callable): Transform pipeline.
        patch_size (int): Patch size.
        stride (int): Stride between patches (patch_size for non-overlapping).
    """
    
    def __init__(self, root_dir, transform=None, patch_size=256, stride=256):
        super().__init__()
        
        self.root_dir = root_dir
        self.transform = transform
        self.patch_size = patch_size
        self.stride = stride
        
        self.dir_a = os.path.join(root_dir, "A")
        self.dir_b = os.path.join(root_dir, "B")
        self.dir_label = os.path.join(root_dir, "label")
        
        # Find images
        extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
        files = []
        for ext in extensions:
            files.extend(glob.glob(os.path.join(self.dir_a, ext)))
        self.image_files = sorted([os.path.basename(f) for f in files])
        
        # Pre-compute patch positions for each image
        self.patches = []
        for filename in self.image_files:
            img = Image.open(os.path.join(self.dir_a, filename))
            w, h = img.size
            
            for y in range(0, h - patch_size + 1, stride):
                for x in range(0, w - patch_size + 1, stride):
                    self.patches.append((filename, x, y))
        
        print(f"[PatchedDataset] {len(self.image_files)} images → {len(self.patches)} patches")
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        filename, x, y = self.patches[idx]
        ps = self.patch_size
        
        img_a = np.array(Image.open(
            os.path.join(self.dir_a, filename)).convert('RGB'))[y:y+ps, x:x+ps]
        img_b = np.array(Image.open(
            os.path.join(self.dir_b, filename)).convert('RGB'))[y:y+ps, x:x+ps]
        mask = np.array(Image.open(
            os.path.join(self.dir_label, filename)).convert('L'))[y:y+ps, x:x+ps]
        mask = (mask > 127).astype(np.float32)
        
        if self.transform:
            transformed = self.transform(image=img_a, image2=img_b, mask=mask)
            img_a = transformed['image']
            img_b = transformed['image2']
            mask = transformed['mask']
        else:
            img_a = torch.from_numpy(img_a.transpose(2, 0, 1)).float() / 255.0
            img_b = torch.from_numpy(img_b.transpose(2, 0, 1)).float() / 255.0
            mask = torch.from_numpy(mask).float()
        
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        
        return {
            'img_a': img_a,
            'img_b': img_b,
            'mask': mask,
            'filename': filename,
            'position': (x, y),
        }


def get_dataloaders(config):
    """
    Create train, validation, and test data loaders.
    
    Args:
        config: Configuration module with dataset settings.
        
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Get transforms
    train_transform = T.get_train_transforms(config)
    val_transform = T.get_val_transforms(config)
    
    # Create datasets
    train_dataset = ChangeDetectionDataset(
        root_dir=config.TRAIN_DIR,
        transform=train_transform,
        patch_size=config.IMG_SIZE,
        is_train=True,
    )
    
    val_dataset = ChangeDetectionDataset(
        root_dir=config.VAL_DIR,
        transform=val_transform,
        patch_size=config.IMG_SIZE,
        is_train=False,
    )
    
    test_dataset = ChangeDetectionDataset(
        root_dir=config.TEST_DIR,
        transform=val_transform,
        patch_size=config.IMG_SIZE,
        is_train=False,
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=False,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        drop_last=False,
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import config
    
    print("Testing dataset loading...")
    try:
        train_loader, val_loader, test_loader = get_dataloaders(config)
        
        # Test one batch
        batch = next(iter(train_loader))
        print(f"\nBatch contents:")
        print(f"  img_a: {batch['img_a'].shape}, dtype={batch['img_a'].dtype}")
        print(f"  img_b: {batch['img_b'].shape}, dtype={batch['img_b'].dtype}")
        print(f"  mask:  {batch['mask'].shape}, dtype={batch['mask'].dtype}")
        print(f"  mask range: [{batch['mask'].min():.1f}, {batch['mask'].max():.1f}]")
        print(f"  filename: {batch['filename']}")
    except FileNotFoundError as e:
        print(f"Dataset not found: {e}")
        print("Please download LEVIR-CD and place it in the data/ directory.")
