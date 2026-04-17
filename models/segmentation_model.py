"""
Creative Hybrid Architecture for Instance Segmentation.

Architecture:
    Input (1024x1024)
        ↓
    ResNet50 Backbone (pretrained)
        ↓
    Feature Pyramid Network (5 scales)
        ↓
    Three decoder paths:
        1. Instance Mask Decoder (UNet-style)
        2. Boundary Map Decoder
        3. Distance Map Decoder
        ↓
    Output Combination & Post-processing

Key Features:
    - Multi-scale feature extraction via FPN
    - Multi-task learning (mask + boundary + distance)
    - Spatial attention mechanisms
    - Dilated convolutions for receptive field
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from typing import Dict, List, Tuple


class SpatialAttention(nn.Module):
    """Spatial attention module."""
    
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 16, kernel_size=1)
        self.conv2 = nn.Conv2d(in_channels // 16, 1, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.conv2(F.relu(self.conv1(x)))
        attention = torch.sigmoid(attention)
        return x * attention


class ConvBlock(nn.Module):
    """Conv-BN-ReLU-Dropout block."""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class UpsampleBlock(nn.Module):
    """Upsample + Conv block."""
    
    def __init__(self, in_channels: int, out_channels: int, scale_factor: int = 2):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False)
        self.conv = ConvBlock(in_channels, out_channels)
        self.attention = SpatialAttention(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = self.conv(x)
        x = self.attention(x)
        return x


class FPNHead(nn.Module):
    """Feature Pyramid Network Head."""
    
    def __init__(self, in_channels_list: List[int], out_channels: int = 256):
        super().__init__()
        self.lateral_convs = nn.ModuleList()
        self.fpn_convs = nn.ModuleList()
        
        for in_channels in in_channels_list:
            lateral_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
            fpn_conv = ConvBlock(out_channels, out_channels, kernel_size=3)
            self.lateral_convs.append(lateral_conv)
            self.fpn_convs.append(fpn_conv)
    
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
            features: List of feature maps from backbone
        
        Returns:
            fpn_features: List of FPN features
        """
        # Lateral connections
        laterals = [
            lateral_conv(features[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        
        # Top-down pathway
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] += F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:],
                mode='bilinear', align_corners=False
            )
        
        # Apply FPN convolutions
        fpn_features = [
            fpn_conv(laterals[i])
            for i, fpn_conv in enumerate(self.fpn_convs)
        ]
        
        return fpn_features


class InstanceMaskDecoder(nn.Module):
    """Decoder for instance mask prediction."""
    
    def __init__(self, in_channels: int = 256, num_classes: int = 2):
        super().__init__()
        self.up1 = UpsampleBlock(in_channels, 128, scale_factor=2)
        self.up2 = UpsampleBlock(128, 64, scale_factor=2)
        self.up3 = UpsampleBlock(64, 32, scale_factor=2)
        self.up4 = UpsampleBlock(32, 16, scale_factor=2)
        
        self.final_conv = nn.Sequential(
            ConvBlock(16, 16, kernel_size=3),
            nn.Conv2d(16, num_classes, kernel_size=1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        x = self.final_conv(x)
        return x


class BoundaryDecoder(nn.Module):
    """Decoder for boundary map prediction (edge detection)."""
    
    def __init__(self, in_channels: int = 256):
        super().__init__()
        # More aggressive upsampling with dilated convolutions
        self.conv1 = nn.Sequential(
            ConvBlock(in_channels, in_channels, kernel_size=3, dilation=2),
            ConvBlock(in_channels, in_channels, kernel_size=3, dilation=2),
        )
        
        self.up1 = UpsampleBlock(in_channels, 128, scale_factor=2)
        self.up2 = UpsampleBlock(128, 64, scale_factor=2)
        self.up3 = UpsampleBlock(64, 32, scale_factor=2)
        self.up4 = UpsampleBlock(32, 16, scale_factor=2)
        
        self.final_conv = nn.Sequential(
            ConvBlock(16, 16, kernel_size=3),
            nn.Conv2d(16, 1, kernel_size=1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        x = self.final_conv(x)
        return x


class DistanceMapDecoder(nn.Module):
    """Decoder for Euclidean distance map prediction."""
    
    def __init__(self, in_channels: int = 256):
        super().__init__()
        self.up1 = UpsampleBlock(in_channels, 128, scale_factor=2)
        self.up2 = UpsampleBlock(128, 64, scale_factor=2)
        self.up3 = UpsampleBlock(64, 32, scale_factor=2)
        self.up4 = UpsampleBlock(32, 16, scale_factor=2)
        
        self.final_conv = nn.Sequential(
            ConvBlock(16, 16, kernel_size=3),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.ReLU(),  # Distance maps are always positive
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.up1(x)
        x = self.up2(x)
        x = self.up3(x)
        x = self.up4(x)
        x = self.final_conv(x)
        return x


class HybridSegmentationModel(nn.Module):
    """
    Creative Hybrid Architecture for Instance Segmentation.
    
    Combines:
        - ResNet50 backbone for feature extraction
        - FPN for multi-scale features
        - Three decoders for mask, boundary, and distance predictions
        - Spatial attention mechanisms
        - Multi-task learning
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        output_stride: int = 32,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.output_stride = output_stride
        
        # ============ BACKBONE: ResNet50 ============
        resnet50 = models.resnet50(pretrained=pretrained)
        
        # Extract features from different stages
        self.stem = nn.Sequential(
            resnet50.conv1,
            resnet50.bn1,
            resnet50.relu,
            resnet50.maxpool,
        )
        
        self.layer1 = resnet50.layer1  # stride 4, 256 channels
        self.layer2 = resnet50.layer2  # stride 8, 512 channels
        self.layer3 = resnet50.layer3  # stride 16, 1024 channels
        self.layer4 = resnet50.layer4  # stride 32, 2048 channels
        
        # ============ FPN ============
        self.fpn = FPNHead(
            in_channels_list=[256, 512, 1024, 2048],
            out_channels=256,
        )
        
        # ============ DECODERS ============
        # Instance mask decoder
        self.mask_decoder = InstanceMaskDecoder(
            in_channels=256,
            num_classes=num_classes,
        )
        
        # Boundary decoder
        self.boundary_decoder = BoundaryDecoder(in_channels=256)
        
        # Distance map decoder
        self.distance_decoder = DistanceMapDecoder(in_channels=256)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, 3, H, W)
        
        Returns:
            Dictionary with outputs:
                - 'mask': Instance mask prediction (B, num_classes, H, W)
                - 'boundary': Boundary map (B, 1, H, W)
                - 'distance': Distance map (B, 1, H, W)
        """
        # ============ BACKBONE ============
        stem_out = self.stem(x)  # stride 4
        
        feat1 = self.layer1(stem_out)   # stride 4, 256 channels
        feat2 = self.layer2(feat1)      # stride 8, 512 channels
        feat3 = self.layer3(feat2)      # stride 16, 1024 channels
        feat4 = self.layer4(feat3)      # stride 32, 2048 channels
        
        features = [feat1, feat2, feat3, feat4]
        
        # ============ FPN ============
        fpn_features = self.fpn(features)
        
        # Use highest resolution FPN feature for decoding
        fpn_out = fpn_features[0]  # Highest resolution
        
        # ============ DECODERS ============
        mask_output = self.mask_decoder(fpn_out)        # (B, num_classes, H, W)
        boundary_output = self.boundary_decoder(fpn_out)  # (B, 1, H, W)
        distance_output = self.distance_decoder(fpn_out)  # (B, 1, H, W)
        
        return {
            'mask': mask_output,
            'boundary': boundary_output,
            'distance': distance_output,
        }
    
    def get_backbone_params(self):
        """Get backbone parameters for separate learning rate."""
        return list(self.stem.parameters()) + \
               list(self.layer1.parameters()) + \
               list(self.layer2.parameters()) + \
               list(self.layer3.parameters()) + \
               list(self.layer4.parameters())
    
    def get_head_params(self):
        """Get head parameters (FPN + Decoders) for separate learning rate."""
        return list(self.fpn.parameters()) + \
               list(self.mask_decoder.parameters()) + \
               list(self.boundary_decoder.parameters()) + \
               list(self.distance_decoder.parameters())
    
    def freeze_backbone(self):
        """Freeze backbone for fine-tuning."""
        for param in self.get_backbone_params():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone."""
        for param in self.get_backbone_params():
            param.requires_grad = True


def create_model(
    num_classes: int = 2,
    pretrained: bool = True,
    device: str = "cuda",
) -> HybridSegmentationModel:
    """Factory function to create model."""
    model = HybridSegmentationModel(
        num_classes=num_classes,
        pretrained=pretrained,
    )
    
    if device == "cuda" and torch.cuda.is_available():
        model = model.cuda()
    
    return model


if __name__ == "__main__":
    # Test model
    print("Testing HybridSegmentationModel...")
    
    model = create_model(num_classes=2, pretrained=True)
    
    # Test input
    x = torch.randn(2, 3, 1024, 1024).cuda() if torch.cuda.is_available() else torch.randn(2, 3, 1024, 1024)
    
    print(f"Input shape: {x.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Forward pass
    if torch.cuda.is_available():
        model.cuda()
        x = x.cuda()
    
    outputs = model(x)
    
    print(f"\nOutputs:")
    for key, val in outputs.items():
        print(f"  {key}: {val.shape}")
    
    print("\n✓ Model test passed!")
