"""
Progressive Upsampling Decoder with Skip Connections.

Progressively upsamples fused change features from coarse to fine resolution,
incorporating skip connections from the multiscale fusion module at each level.
Produces the final binary change probability map.

Architecture:
    Fused Features (Scale 4: 512ch, 8x8)
        → DecoderBlock4 + Skip(Scale 3) → (256ch, 16x16)
        → DecoderBlock3 + Skip(Scale 2) → (128ch, 32x32)
        → DecoderBlock2 + Skip(Scale 1) → (64ch, 64x64)
        → DecoderBlock1                 → (32ch, 128x128)
        → Upsample + ClassificationHead → (1ch, 256x256)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNReLU(nn.Module):
    """Convolution + BatchNorm + ReLU block."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super(ConvBNReLU, self).__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    """
    Single decoder block with upsampling and skip connection.
    
    Performs bilinear upsampling, concatenates skip connection features,
    and applies two rounds of Conv-BN-ReLU for refinement.
    
    Args:
        in_channels (int): Input channels from the previous decoder stage.
        skip_channels (int): Channels from the skip connection.
        out_channels (int): Output channels of this decoder block.
    """
    
    def __init__(self, in_channels, skip_channels, out_channels):
        super(DecoderBlock, self).__init__()
        
        # Double convolution after concatenation
        self.conv1 = ConvBNReLU(in_channels + skip_channels, out_channels)
        self.conv2 = ConvBNReLU(out_channels, out_channels)
        
        # Optional residual connection
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ) if (in_channels + skip_channels) != out_channels else nn.Identity()
    
    def forward(self, x, skip=None):
        """
        Args:
            x (Tensor): Input from previous decoder stage (B, C_in, H, W)
            skip (Tensor, optional): Skip connection features (B, C_skip, H*2, W*2)
            
        Returns:
            Tensor: Refined features (B, C_out, H*2, W*2)
        """
        # Upsample to match skip connection spatial size
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
            x = torch.cat([x, skip], dim=1)  # (B, C_in + C_skip, H, W)
        else:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
        
        # Residual path
        residual = self.residual(x)
        
        # Main path
        out = self.conv1(x)
        out = self.conv2(out)
        
        return out + residual


class Decoder(nn.Module):
    """
    Full decoder with progressive upsampling and skip connections.
    
    Takes multiscale fused change features and progressively upsamples
    them back to the input resolution, producing a binary change map.
    Supports deep supervision with auxiliary classification heads at
    intermediate stages.
    
    Args:
        encoder_channels (list[int]): Channel dimensions from the encoder/fusion.
            Default: [64, 128, 256, 512]
        decoder_channels (list[int]): Channel dimensions for decoder stages.
            Default: [256, 128, 64, 32]
        num_classes (int): Number of output classes (1 for binary).
        deep_supervision (bool): Whether to produce auxiliary outputs.
    """
    
    def __init__(
        self,
        encoder_channels=[64, 128, 256, 512],
        decoder_channels=[256, 128, 64, 32],
        num_classes=1,
        deep_supervision=True,
    ):
        super(Decoder, self).__init__()
        
        self.deep_supervision = deep_supervision
        
        # Decoder blocks (from coarsest to finest)
        # Block 1: 512 → 256 (with skip from scale 3: 256ch)
        self.dec4 = DecoderBlock(encoder_channels[3], encoder_channels[2], decoder_channels[0])
        
        # Block 2: 256 → 128 (with skip from scale 2: 128ch)
        self.dec3 = DecoderBlock(decoder_channels[0], encoder_channels[1], decoder_channels[1])
        
        # Block 3: 128 → 64 (with skip from scale 1: 64ch)
        self.dec2 = DecoderBlock(decoder_channels[1], encoder_channels[0], decoder_channels[2])
        
        # Block 4: 64 → 32 (no skip, just upsample)
        self.dec1 = DecoderBlock(decoder_channels[2], 0, decoder_channels[3])
        
        # Final classification head
        self.final_conv = nn.Sequential(
            nn.Conv2d(decoder_channels[3], decoder_channels[3], 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels[3]),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_channels[3], num_classes, 1),
        )
        
        # Deep supervision auxiliary heads
        if deep_supervision:
            self.aux_head3 = nn.Conv2d(decoder_channels[0], num_classes, 1)
            self.aux_head2 = nn.Conv2d(decoder_channels[1], num_classes, 1)
            self.aux_head1 = nn.Conv2d(decoder_channels[2], num_classes, 1)
    
    def forward(self, fused_features, target_size=None):
        """
        Args:
            fused_features (list[Tensor]): Multiscale fused change features
                [scale1 (64ch), scale2 (128ch), scale3 (256ch), scale4 (512ch)]
            target_size (tuple, optional): Target spatial size (H, W) for output.
            
        Returns:
            dict: {
                'main': Final change map (B, 1, H, W),
                'aux3': Auxiliary output from decoder stage 3 (if deep_supervision),
                'aux2': Auxiliary output from decoder stage 2 (if deep_supervision),
                'aux1': Auxiliary output from decoder stage 1 (if deep_supervision),
            }
        """
        f1, f2, f3, f4 = fused_features  # Fine to coarse
        
        # Progressive decoding
        d4 = self.dec4(f4, skip=f3)   # (B, 256, 16, 16)
        d3 = self.dec3(d4, skip=f2)   # (B, 128, 32, 32)
        d2 = self.dec2(d3, skip=f1)   # (B, 64, 64, 64)
        d1 = self.dec1(d2, skip=None) # (B, 32, 128, 128)
        
        # Final classification
        if target_size is None:
            target_size = (f1.shape[2] * 4, f1.shape[3] * 4)  # Back to input size
        
        out = F.interpolate(d1, size=target_size, mode='bilinear', align_corners=True)
        out = self.final_conv(out)  # (B, 1, H, W)
        
        outputs = {'main': out}
        
        # Deep supervision auxiliary outputs
        if self.deep_supervision and self.training:
            aux3 = self.aux_head3(d4)
            aux3 = F.interpolate(aux3, size=target_size, mode='bilinear', align_corners=True)
            
            aux2 = self.aux_head2(d3)
            aux2 = F.interpolate(aux2, size=target_size, mode='bilinear', align_corners=True)
            
            aux1 = self.aux_head1(d2)
            aux1 = F.interpolate(aux1, size=target_size, mode='bilinear', align_corners=True)
            
            outputs['aux3'] = aux3
            outputs['aux2'] = aux2
            outputs['aux1'] = aux1
        
        return outputs


if __name__ == "__main__":
    # Test the decoder
    decoder = Decoder(deep_supervision=True)
    decoder.train()
    
    print(f"Decoder parameters: {sum(p.numel() for p in decoder.parameters()):,}")
    
    # Simulate fused features
    fused = [
        torch.randn(2, 64, 64, 64),
        torch.randn(2, 128, 32, 32),
        torch.randn(2, 256, 16, 16),
        torch.randn(2, 512, 8, 8),
    ]
    
    outputs = decoder(fused, target_size=(256, 256))
    
    print("\nDecoder outputs:")
    for name, tensor in outputs.items():
        print(f"  {name}: {list(tensor.shape)}")
