"""
Siamese Encoder using ResNet-18 Backbone.

Extracts multi-scale features from bi-temporal image pairs using a
weight-shared ResNet-18 encoder. Produces feature maps at 4 scales
for subsequent multiscale fusion and change detection.

Architecture:
    Input Image (3, 256, 256)
        → Conv1 + BN + ReLU + MaxPool   → (64, 64, 64)    [Scale 1]
        → ResNet Layer1                  → (64, 64, 64)    [Scale 1]
        → ResNet Layer2                  → (128, 32, 32)   [Scale 2]
        → ResNet Layer3                  → (256, 16, 16)   [Scale 3]
        → ResNet Layer4                  → (512, 8, 8)     [Scale 4]
"""

import torch
import torch.nn as nn
import torchvision.models as models


class SiameseEncoder(nn.Module):
    """
    Siamese Encoder with ResNet-18 backbone for bi-temporal feature extraction.
    
    Uses weight-shared ResNet-18 to extract hierarchical features from both
    pre-change and post-change images at 4 different spatial scales.
    
    Args:
        pretrained (bool): Whether to use ImageNet pretrained weights.
        freeze_bn (bool): Whether to freeze BatchNorm layers during training.
    """
    
    def __init__(self, pretrained=True, freeze_bn=False):
        super(SiameseEncoder, self).__init__()
        
        # Load ResNet-18 backbone
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
            resnet = models.resnet18(weights=weights)
        else:
            resnet = models.resnet18(weights=None)
        
        # Split ResNet into stages for multi-scale feature extraction
        # Stage 0: Initial convolution (3 → 64 channels, stride 2 + maxpool stride 2)
        self.stage0 = nn.Sequential(
            resnet.conv1,     # 7x7, stride 2
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,   # 3x3, stride 2
        )
        
        # Stage 1-4: ResNet residual blocks
        self.stage1 = resnet.layer1  # 64 channels,  64x64
        self.stage2 = resnet.layer2  # 128 channels, 32x32
        self.stage3 = resnet.layer3  # 256 channels, 16x16
        self.stage4 = resnet.layer4  # 512 channels, 8x8
        
        # Output channel dimensions at each scale
        self.out_channels = [64, 128, 256, 512]
        
        if freeze_bn:
            self._freeze_bn()
    
    def _freeze_bn(self):
        """Freeze all BatchNorm layers."""
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False
    
    def forward_single(self, x):
        """
        Forward pass for a single image.
        
        Args:
            x (Tensor): Input image tensor of shape (B, 3, H, W)
            
        Returns:
            list[Tensor]: Multi-scale feature maps [f1, f2, f3, f4]
                f1: (B, 64,  H/4,  W/4)
                f2: (B, 128, H/8,  W/8)
                f3: (B, 256, H/16, W/16)
                f4: (B, 512, H/32, W/32)
        """
        features = []
        
        x = self.stage0(x)       # (B, 64, H/4, W/4)
        x = self.stage1(x)       # (B, 64, H/4, W/4)
        features.append(x)      # Scale 1
        
        x = self.stage2(x)       # (B, 128, H/8, W/8)
        features.append(x)      # Scale 2
        
        x = self.stage3(x)       # (B, 256, H/16, W/16)
        features.append(x)      # Scale 3
        
        x = self.stage4(x)       # (B, 512, H/32, W/32)
        features.append(x)      # Scale 4
        
        return features
    
    def forward(self, img_a, img_b):
        """
        Forward pass for bi-temporal image pair (weight-shared).
        
        Args:
            img_a (Tensor): Pre-change image (B, 3, H, W)
            img_b (Tensor): Post-change image (B, 3, H, W)
            
        Returns:
            tuple: (features_a, features_b)
                Each is a list of 4 multi-scale feature tensors.
        """
        features_a = self.forward_single(img_a)
        features_b = self.forward_single(img_b)
        
        return features_a, features_b


if __name__ == "__main__":
    # Test the encoder
    model = SiameseEncoder(pretrained=True)
    print(f"Encoder parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Dummy input
    img_a = torch.randn(2, 3, 256, 256)
    img_b = torch.randn(2, 3, 256, 256)
    
    feats_a, feats_b = model(img_a, img_b)
    
    print("\nFeature map shapes:")
    for i, (fa, fb) in enumerate(zip(feats_a, feats_b)):
        print(f"  Scale {i+1}: A={list(fa.shape)}, B={list(fb.shape)}")
