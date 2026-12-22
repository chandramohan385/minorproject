"""
Data Augmentation Pipeline using Albumentations.

Provides synchronized augmentation transforms for bi-temporal image pairs
and their corresponding change masks. All transforms are applied identically
to both images and the mask to maintain spatial consistency.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


def get_train_transforms(config):
    """
    Get training augmentation pipeline.
    
    Applies random geometric and photometric augmentations to increase
    training data diversity. All transforms are synchronized across
    the image pair and mask.
    
    Args:
        config: Configuration module with augmentation settings.
        
    Returns:
        albumentations.Compose: Training transform pipeline.
    """
    transform_list = []
    
    aug_config = config.AUGMENTATION
    
    # Geometric augmentations
    if aug_config.get("horizontal_flip", True):
        transform_list.append(A.HorizontalFlip(p=0.5))
    
    if aug_config.get("vertical_flip", True):
        transform_list.append(A.VerticalFlip(p=0.5))
    
    if aug_config.get("random_rotate90", True):
        transform_list.append(A.RandomRotate90(p=0.5))
    
    # Photometric augmentations (applied to images only, not mask)
    if aug_config.get("color_jitter", True):
        brightness = aug_config.get("brightness_limit", 0.2)
        contrast = aug_config.get("contrast_limit", 0.2)
        transform_list.append(
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=brightness,
                    contrast_limit=contrast,
                    p=1.0,
                ),
                A.CLAHE(clip_limit=4.0, p=1.0),
                A.HueSaturationValue(
                    hue_shift_limit=10,
                    sat_shift_limit=20,
                    val_shift_limit=20,
                    p=1.0,
                ),
            ], p=0.5)
        )
    
    if aug_config.get("gaussian_noise", True):
        var_limit = aug_config.get("noise_var_limit", (10.0, 50.0))
        transform_list.append(
            A.GaussNoise(var_limit=var_limit, p=0.3)
        )
    
    # Additional augmentations for robustness (mild)
    transform_list.extend([
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
        ], p=0.2),
    ])
    
    # Normalization and tensor conversion (always applied)
    transform_list.extend([
        A.Normalize(mean=config.MEAN, std=config.STD),
        ToTensorV2(),
    ])
    
    return A.Compose(
        transform_list,
        additional_targets={'image2': 'image'},
    )


def get_val_transforms(config):
    """
    Get validation/test transform pipeline.
    
    Only applies normalization and tensor conversion — no augmentation.
    
    Args:
        config: Configuration module.
        
    Returns:
        albumentations.Compose: Validation transform pipeline.
    """
    return A.Compose(
        [
            A.Normalize(mean=config.MEAN, std=config.STD),
            ToTensorV2(),
        ],
        additional_targets={'image2': 'image'},
    )


def get_inference_transforms(config=None):
    """
    Get inference transform pipeline for single image pairs.
    
    Args:
        config: Configuration module. If None, uses ImageNet defaults.
        
    Returns:
        albumentations.Compose: Inference transform pipeline.
    """
    if config is None:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    else:
        mean = config.MEAN
        std = config.STD
    
    return A.Compose(
        [
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ],
        additional_targets={'image2': 'image'},
    )


if __name__ == "__main__":
    import numpy as np
    
    # Create dummy config
    class DummyConfig:
        IMG_SIZE = 256
        MEAN = [0.485, 0.456, 0.406]
        STD = [0.229, 0.224, 0.225]
        AUGMENTATION = {
            "horizontal_flip": True,
            "vertical_flip": True,
            "random_rotate90": True,
            "color_jitter": True,
            "brightness_limit": 0.2,
            "contrast_limit": 0.2,
            "gaussian_noise": True,
            "noise_var_limit": (10.0, 50.0),
        }
    
    config = DummyConfig()
    
    # Test transforms
    train_tf = get_train_transforms(config)
    val_tf = get_val_transforms(config)
    
    # Create dummy images
    img_a = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    img_b = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    mask = np.random.randint(0, 2, (256, 256), dtype=np.float32)
    
    # Apply train transform
    result = train_tf(image=img_a, image2=img_b, mask=mask)
    print(f"Train transform:")
    print(f"  image:  {result['image'].shape}, dtype={result['image'].dtype}")
    print(f"  image2: {result['image2'].shape}, dtype={result['image2'].dtype}")
    print(f"  mask:   {result['mask'].shape}, dtype={result['mask'].dtype}")
    
    # Apply val transform
    result = val_tf(image=img_a, image2=img_b, mask=mask)
    print(f"\nVal transform:")
    print(f"  image:  {result['image'].shape}, dtype={result['image'].dtype}")
    print(f"  image2: {result['image2'].shape}, dtype={result['image2'].dtype}")
    print(f"  mask:   {result['mask'].shape}, dtype={result['mask'].dtype}")
    
    print("\n✓ Transforms tested successfully!")
