"""
Multiscale Difference and Attention Fusion Module.

Computes element-wise differences between bi-temporal feature maps at each scale,
applies channel and spatial attention to highlight meaningful changes,
and fuses features across scales for robust change detection.

Architecture:
    Features A (4 scales) ─┐
                           ├─► Absolute Difference (per scale) ─► Channel Attention ─► Spatial Attention ─► Fused Features
    Features B (4 scales) ─┘
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation style channel attention module.
    
    Learns to weight feature channels based on their importance
    for change detection, suppressing irrelevant channels (e.g., 
    those responding to illumination changes).
    
    Args:
        in_channels (int): Number of input channels.
        reduction (int): Channel reduction ratio for the bottleneck.
    """
    
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        
        mid_channels = max(in_channels // reduction, 8)
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, in_channels, 1, bias=False),
        )
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Args:
            x (Tensor): (B, C, H, W)
        Returns:
            Tensor: Channel-attended features (B, C, H, W)
        """
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attention = self.sigmoid(avg_out + max_out)
        return x * attention


class SpatialAttention(nn.Module):
    """
    Spatial attention module that highlights spatially relevant change regions.
    
    Computes a spatial attention map using max-pooled and avg-pooled features
    along the channel dimension, helping the network focus on areas where
    changes are most likely.
    
    Args:
        kernel_size (int): Convolution kernel size for spatial attention.
    """
    
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        """
        Args:
            x (Tensor): (B, C, H, W)
        Returns:
            Tensor: Spatially-attended features (B, C, H, W)
        """
        avg_out = torch.mean(x, dim=1, keepdim=True)   # (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # (B, 1, H, W)
        combined = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)
        attention = self.sigmoid(self.conv(combined))     # (B, 1, H, W)
        return x * attention


class CBAM(nn.Module):
    """
    Convolutional Block Attention Module (CBAM).
    
    Sequentially applies channel attention then spatial attention
    to refine feature representations for change detection.
    
    Args:
        in_channels (int): Number of input channels.
        reduction (int): Channel attention reduction ratio.
        kernel_size (int): Spatial attention kernel size.
    """
    
    def __init__(self, in_channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)
    
    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class DifferenceModule(nn.Module):
    """
    Computes and processes the difference between bi-temporal feature maps.
    
    Uses absolute difference followed by convolution refinement and 
    CBAM attention to produce meaningful change features at a single scale.
    
    Args:
        in_channels (int): Number of input channels (per feature map).
        out_channels (int): Number of output channels.
    """
    
    def __init__(self, in_channels, out_channels=None):
        super(DifferenceModule, self).__init__()
        
        if out_channels is None:
            out_channels = in_channels
        
        # Process absolute difference features
        self.diff_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        
        # Attention refinement
        self.attention = CBAM(out_channels, reduction=16)
        
        # Also process concatenated features for richer representation
        self.concat_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        
        # Fuse difference and concatenation paths
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, feat_a, feat_b):
        """
        Args:
            feat_a (Tensor): Feature map from image A (B, C, H, W)
            feat_b (Tensor): Feature map from image B (B, C, H, W)
            
        Returns:
            Tensor: Change-aware features (B, out_channels, H, W)
        """
        # Absolute difference path
        diff = torch.abs(feat_a - feat_b)
        diff = self.diff_conv(diff)
        diff = self.attention(diff)
        
        # Concatenation path (captures more complex relationships)
        concat = torch.cat([feat_a, feat_b], dim=1)
        concat = self.concat_conv(concat)
        
        # Fuse both paths
        fused = torch.cat([diff, concat], dim=1)
        fused = self.fuse_conv(fused)
        
        return fused


class MultiscaleFusion(nn.Module):
    """
    Multiscale Feature Fusion Module.
    
    Processes bi-temporal features at all 4 scales through DifferenceModules,
    then performs cross-scale feature fusion using top-down pathway
    with lateral connections (similar to FPN).
    
    Args:
        encoder_channels (list[int]): Channel dimensions at each encoder scale.
            Default: [64, 128, 256, 512] for ResNet-18.
    """
    
    def __init__(self, encoder_channels=[64, 128, 256, 512]):
        super(MultiscaleFusion, self).__init__()
        
        self.num_scales = len(encoder_channels)
        
        # Difference modules at each scale
        self.diff_modules = nn.ModuleList([
            DifferenceModule(ch, ch) for ch in encoder_channels
        ])
        
        # Top-down fusion pathway (coarse to fine)
        # Lateral connections: 1x1 conv to match channels
        self.lateral_convs = nn.ModuleList()
        self.topdown_convs = nn.ModuleList()
        
        for i in range(self.num_scales - 1):
            # Reduce higher-level channels to match lower-level
            self.lateral_convs.append(
                nn.Conv2d(encoder_channels[i + 1], encoder_channels[i], 1, bias=False)
            )
            # Smooth after fusion
            self.topdown_convs.append(nn.Sequential(
                nn.Conv2d(encoder_channels[i] * 2, encoder_channels[i], 3, padding=1, bias=False),
                nn.BatchNorm2d(encoder_channels[i]),
                nn.ReLU(inplace=True),
            ))
        
        self.out_channels = encoder_channels
    
    def forward(self, features_a, features_b):
        """
        Args:
            features_a (list[Tensor]): Multi-scale features from image A
            features_b (list[Tensor]): Multi-scale features from image B
            
        Returns:
            list[Tensor]: Fused multi-scale change features (coarse to fine)
        """
        # Step 1: Compute change features at each scale
        change_features = []
        for i in range(self.num_scales):
            cf = self.diff_modules[i](features_a[i], features_b[i])
            change_features.append(cf)
        
        # Step 2: Top-down feature fusion (FPN-style)
        # Start from the coarsest scale and propagate to finer scales
        enhanced_features = [None] * self.num_scales
        enhanced_features[-1] = change_features[-1]  # Coarsest scale unchanged
        
        for i in range(self.num_scales - 2, -1, -1):
            # Upsample coarser feature and reduce channels
            coarse = self.lateral_convs[i](enhanced_features[i + 1])
            coarse = F.interpolate(
                coarse, 
                size=change_features[i].shape[2:], 
                mode='bilinear', 
                align_corners=True
            )
            
            # Concatenate with current scale and smooth
            combined = torch.cat([change_features[i], coarse], dim=1)
            enhanced_features[i] = self.topdown_convs[i](combined)
        
        return enhanced_features


if __name__ == "__main__":
    # Test the multiscale fusion module
    encoder_channels = [64, 128, 256, 512]
    fusion = MultiscaleFusion(encoder_channels)
    
    print(f"Fusion parameters: {sum(p.numel() for p in fusion.parameters()):,}")
    
    # Simulate multi-scale features
    feats_a = [
        torch.randn(2, 64, 64, 64),
        torch.randn(2, 128, 32, 32),
        torch.randn(2, 256, 16, 16),
        torch.randn(2, 512, 8, 8),
    ]
    feats_b = [
        torch.randn(2, 64, 64, 64),
        torch.randn(2, 128, 32, 32),
        torch.randn(2, 256, 16, 16),
        torch.randn(2, 512, 8, 8),
    ]
    
    fused = fusion(feats_a, feats_b)
    
    print("\nFused feature shapes:")
    for i, f in enumerate(fused):
        print(f"  Scale {i+1}: {list(f.shape)}")
