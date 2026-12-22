"""
Configuration file for Urban Change Detection System.
All hyperparameters, paths, and settings are defined here.
Optimized for RTX 3050 (4GB VRAM).
"""

import os
import torch

# ============================================================
# Project Paths
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DATASET_DIR = os.path.join(DATA_DIR, "LEVIR-CD")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
LOG_DIR = os.path.join(PROJECT_ROOT, "runs")  # TensorBoard logs

# Create directories if they don't exist
for d in [DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# Device Configuration
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 4 if torch.cuda.is_available() else 0
PIN_MEMORY = torch.cuda.is_available()

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME = "LEVIR-CD"
IMG_SIZE = 256          # Input image size (256x256 patches)
ORIGINAL_SIZE = 1024    # Original LEVIR-CD image size
NUM_CLASSES = 1         # Binary change detection (change / no-change)
IN_CHANNELS = 3         # RGB images

# Dataset split paths
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
TEST_DIR = os.path.join(DATASET_DIR, "test")

# ============================================================
# Model Configuration
# ============================================================
BACKBONE = "resnet18"           # Encoder backbone
PRETRAINED = True               # Use ImageNet pretrained weights
ENCODER_CHANNELS = [64, 128, 256, 512]  # Feature channels at each scale
DECODER_CHANNELS = [256, 128, 64, 32]   # Decoder channel progression
FUSION_METHOD = "diff_attention"         # Multiscale fusion method
DEEP_SUPERVISION = True         # Use auxiliary losses at intermediate stages

# ============================================================
# Training Configuration (Optimized for RTX 3050 4GB VRAM)
# ============================================================
BATCH_SIZE = 4              # Conservative for 4GB VRAM
EPOCHS = 100                # Total training epochs
LEARNING_RATE = 1e-4        # Initial learning rate
WEIGHT_DECAY = 1e-4         # AdamW weight decay
MIN_LR = 1e-6              # Minimum learning rate for scheduler

# Optimizer
OPTIMIZER = "adamw"          # adamw, adam, sgd
MOMENTUM = 0.9               # SGD momentum (if used)
BETAS = (0.9, 0.999)        # Adam betas

# Scheduler
SCHEDULER = "cosine"         # cosine, step, plateau
STEP_SIZE = 30               # StepLR step size
GAMMA = 0.1                  # StepLR gamma
T_MAX = 100                  # CosineAnnealing T_max (set to EPOCHS)

# Loss
LOSS_FN = "bce_dice"         # bce, dice, bce_dice, focal
BCE_WEIGHT = 0.5             # Weight for BCE in combined loss
DICE_WEIGHT = 0.5            # Weight for Dice in combined loss
FOCAL_ALPHA = 0.25           # Focal loss alpha
FOCAL_GAMMA = 2.0            # Focal loss gamma

# Training tricks
USE_AMP = True               # Mixed precision training (saves VRAM on RTX 3050)
GRAD_ACCUMULATION = 2        # Gradient accumulation steps (effective batch=8)
EARLY_STOPPING_PATIENCE = 15 # Stop if no improvement for N epochs
SAVE_BEST_ONLY = True        # Only save the best model checkpoint

# ============================================================
# Augmentation Configuration
# ============================================================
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

# Normalization (ImageNet statistics)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ============================================================
# Evaluation Configuration
# ============================================================
EVAL_BATCH_SIZE = 8          # Can use larger batch for evaluation
THRESHOLD = 0.5              # Probability threshold for binary prediction

# ============================================================
# Web Application Configuration
# ============================================================
WEBAPP_HOST = "0.0.0.0"
WEBAPP_PORT = 5000
WEBAPP_DEBUG = True
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max upload
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "tif", "tiff", "bmp"}

# ============================================================
# Logging Configuration
# ============================================================
LOG_INTERVAL = 10            # Log every N batches
VAL_INTERVAL = 1             # Validate every N epochs
SAVE_INTERVAL = 5            # Save checkpoint every N epochs
VIS_SAMPLES = 4              # Number of samples to visualize during validation

# ============================================================
# Dataset Download Configuration
# ============================================================
LEVIR_CD_URL = "https://drive.google.com/uc?id=1RUBC0VSMOJm8ac-W0OPbWPDDfIlMxbGi"
LEVIR_CD_FILENAME = "LEVIR-CD.zip"


def get_config_dict():
    """Return all config as a dictionary for logging."""
    return {
        "dataset": DATASET_NAME,
        "img_size": IMG_SIZE,
        "backbone": BACKBONE,
        "pretrained": PRETRAINED,
        "batch_size": BATCH_SIZE,
        "effective_batch_size": BATCH_SIZE * GRAD_ACCUMULATION,
        "epochs": EPOCHS,
        "lr": LEARNING_RATE,
        "optimizer": OPTIMIZER,
        "scheduler": SCHEDULER,
        "loss": LOSS_FN,
        "use_amp": USE_AMP,
        "device": str(DEVICE),
        "deep_supervision": DEEP_SUPERVISION,
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Urban Change Detection System - Configuration")
    print("=" * 60)
    for k, v in get_config_dict().items():
        print(f"  {k:25s}: {v}")
    print(f"  {'device_name':25s}: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"  {'gpu_memory':25s}: {mem:.1f} GB")
    print("=" * 60)
