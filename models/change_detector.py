"""
Full Change Detection Model.

Assembles the complete deep multiscale change detection network:
    Siamese Encoder → Multiscale Fusion → Decoder → Change Map

This is the main model class that should be instantiated for
training, evaluation, and inference.
"""

import torch
import torch.nn as nn

from .encoder import SiameseEncoder
from .multiscale_fusion import MultiscaleFusion
from .decoder import Decoder


class ChangeDetector(nn.Module):
    """
    Deep Multiscale Change Detection Network.
    
    Full architecture for urban change detection from bi-temporal satellite imagery.
    Uses a Siamese encoder with shared weights, multiscale difference computation
    with channel and spatial attention, and a progressive decoder with skip connections.
    
    Args:
        in_channels (int): Number of input image channels (3 for RGB).
        num_classes (int): Number of output classes (1 for binary change detection).
        backbone (str): Encoder backbone name ('resnet18').
        pretrained (bool): Whether to use ImageNet pretrained backbone.
        encoder_channels (list[int]): Feature channels at each encoder scale.
        decoder_channels (list[int]): Feature channels at each decoder stage.
        deep_supervision (bool): Whether to use deep supervision during training.
    """
    
    def __init__(
        self,
        in_channels=3,
        num_classes=1,
        backbone="resnet18",
        pretrained=True,
        encoder_channels=[64, 128, 256, 512],
        decoder_channels=[256, 128, 64, 32],
        deep_supervision=True,
    ):
        super(ChangeDetector, self).__init__()
        
        self.deep_supervision = deep_supervision
        
        # 1. Siamese Encoder (weight-shared)
        self.encoder = SiameseEncoder(
            pretrained=pretrained,
        )
        
        # 2. Multiscale Difference + Attention Fusion
        self.fusion = MultiscaleFusion(
            encoder_channels=encoder_channels,
        )
        
        # 3. Progressive Decoder with Skip Connections
        self.decoder = Decoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            num_classes=num_classes,
            deep_supervision=deep_supervision,
        )
        
        # Initialize decoder weights
        self._init_decoder_weights()
    
    def _init_decoder_weights(self):
        """Initialize weights for decoder and fusion modules using Kaiming init."""
        for module in [self.fusion, self.decoder]:
            for m in module.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, img_a, img_b):
        """
        Forward pass for change detection.
        
        Args:
            img_a (Tensor): Pre-change image (B, 3, H, W)
            img_b (Tensor): Post-change image (B, 3, H, W)
            
        Returns:
            dict: {
                'main': Change probability map (B, 1, H, W),
                'aux3': Auxiliary output (if deep_supervision and training),
                'aux2': Auxiliary output (if deep_supervision and training),
                'aux1': Auxiliary output (if deep_supervision and training),
            }
        """
        # Get target spatial size
        target_size = (img_a.shape[2], img_a.shape[3])
        
        # 1. Extract multi-scale features from both images
        features_a, features_b = self.encoder(img_a, img_b)
        
        # 2. Compute and fuse multi-scale change features
        fused_features = self.fusion(features_a, features_b)
        
        # 3. Decode to produce change map
        outputs = self.decoder(fused_features, target_size=target_size)
        
        return outputs
    
    def predict(self, img_a, img_b, threshold=0.5):
        """
        Inference-mode prediction with sigmoid and thresholding.
        
        Args:
            img_a (Tensor): Pre-change image (B, 3, H, W)
            img_b (Tensor): Post-change image (B, 3, H, W)
            threshold (float): Probability threshold for binary prediction.
            
        Returns:
            tuple: (probability_map, binary_map)
                probability_map: (B, 1, H, W) float tensor
                binary_map: (B, 1, H, W) binary tensor
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(img_a, img_b)
            prob_map = torch.sigmoid(outputs['main'])
            binary_map = (prob_map > threshold).float()
        
        return prob_map, binary_map
    
    def get_parameter_groups(self, lr=1e-4):
        """
        Get parameter groups with different learning rates.
        
        Encoder (pretrained) gets lower LR, decoder/fusion gets full LR.
        
        Args:
            lr (float): Base learning rate.
            
        Returns:
            list[dict]: Parameter groups for optimizer.
        """
        return [
            {
                "params": self.encoder.parameters(),
                "lr": lr * 0.1,  # Lower LR for pretrained backbone
                "name": "encoder",
            },
            {
                "params": self.fusion.parameters(),
                "lr": lr,
                "name": "fusion",
            },
            {
                "params": self.decoder.parameters(),
                "lr": lr,
                "name": "decoder",
            },
        ]
    
    def count_parameters(self):
        """Count total and trainable parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable


def build_model(config=None):
    """
    Build the change detection model from config.
    
    Args:
        config: Configuration module. If None, uses default settings.
        
    Returns:
        ChangeDetector: The change detection model.
    """
    if config is None:
        # Default settings
        model = ChangeDetector(
            in_channels=3,
            num_classes=1,
            backbone="resnet18",
            pretrained=True,
            encoder_channels=[64, 128, 256, 512],
            decoder_channels=[256, 128, 64, 32],
            deep_supervision=True,
        )
    else:
        model = ChangeDetector(
            in_channels=config.IN_CHANNELS,
            num_classes=config.NUM_CLASSES,
            backbone=config.BACKBONE,
            pretrained=config.PRETRAINED,
            encoder_channels=config.ENCODER_CHANNELS,
            decoder_channels=config.DECODER_CHANNELS,
            deep_supervision=config.DEEP_SUPERVISION,
        )
    
    return model


if __name__ == "__main__":
    # Test the full model
    print("=" * 60)
    print("Urban Change Detection - Full Model Test")
    print("=" * 60)
    
    model = build_model()
    total, trainable = model.count_parameters()
    print(f"\nTotal parameters:     {total:>12,}")
    print(f"Trainable parameters: {trainable:>12,}")
    
    # Test forward pass
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    img_a = torch.randn(2, 3, 256, 256).to(device)
    img_b = torch.randn(2, 3, 256, 256).to(device)
    
    # Training mode (with deep supervision)
    model.train()
    outputs = model(img_a, img_b)
    print(f"\n[Training Mode]")
    for name, tensor in outputs.items():
        print(f"  {name}: {list(tensor.shape)}")
    
    # Inference mode
    prob_map, binary_map = model.predict(img_a, img_b)
    print(f"\n[Inference Mode]")
    print(f"  Probability map: {list(prob_map.shape)}, range=[{prob_map.min():.4f}, {prob_map.max():.4f}]")
    print(f"  Binary map:      {list(binary_map.shape)}, unique={binary_map.unique().tolist()}")
    
    # Memory usage estimate
    if torch.cuda.is_available():
        mem = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"\n  GPU Memory (peak): {mem:.1f} MB")
    
    print("\n✓ All tests passed!")
