"""
Loss functions for instance segmentation.
Includes Lovász loss, boundary loss, and dice loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


class LovaszSoftmaxLoss(nn.Module):
    """
    Lovász-Softmax loss.
    Paper: "The Lovász-Softmax loss: A tractable surrogate for the optimization
    of the intersection-over-union measure in neural networks"
    """
    
    def __init__(self, num_classes: int = 2, ignore_index: Optional[int] = None):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: (B, C, H, W) logits
            targets: (B, H, W) ground truth labels
        """
        total_loss = 0.0
        
        for c in range(self.num_classes):
            if c == self.ignore_index:
                continue
            
            # Extract binary problem
            target_c = (targets == c).float()
            pred_c = predictions[:, c, :, :]
            
            # Lovász loss for this class
            loss_c = self._lovasz_softmax_flat(pred_c, target_c)
            total_loss += loss_c
        
        return total_loss / max(self.num_classes - (1 if self.ignore_index is not None else 0), 1)
    
    @staticmethod
    def _lovasz_softmax_flat(predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute Lovász loss for flattened predictions and targets."""
        m = torch.sigmoid(predictions)
        errors = (1. - targets) * m + targets * (1. - m)
        errors_sorted, perm = torch.sort(errors.view(-1), descending=True)
        targets_sorted = targets.view(-1)[perm]
        
        intersection = torch.cumsum(targets_sorted, dim=0)
        union = torch.arange(targets_sorted.numel(), device=targets_sorted.device, dtype=targets_sorted.dtype) - intersection + torch.sum(targets_sorted)
        
        jaccard = 1. - intersection.float() / union.float()
        jaccard[1:] = jaccard[:-1] - jaccard[1:]
        
        loss = torch.dot(errors_sorted, jaccard)
        return loss


class BoundaryLoss(nn.Module):
    """
    Boundary loss for better edge detection.
    Focuses on correct prediction of cell boundaries.
    """
    
    def __init__(self, weight: float = 1.0):
        super().__init__()
        self.weight = weight
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: (B, 1, H, W) boundary map predictions
            targets: (B, H, W) ground truth binary mask
        """
        # Create boundary target from mask
        target_boundary = self._create_boundary(targets)
        
        # Sigmoid predictions to [0, 1]
        pred_sigmoid = torch.sigmoid(predictions.squeeze(1))
        
        # Weighted BCE loss (emphasize boundaries)
        pos_weight = target_boundary.float() * 3.0 + 1.0  # Higher weight for boundaries
        bce_loss = F.binary_cross_entropy(
            pred_sigmoid,
            target_boundary.float(),
            weight=pos_weight,
            reduction='mean'
        )
        
        return bce_loss * self.weight
    
    @staticmethod
    def _create_boundary(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
        """Create boundary map from binary mask."""
        # Dilate
        kernel = torch.ones(1, 1, kernel_size, kernel_size, device=mask.device)
        mask_dilated = F.conv2d(mask.float().unsqueeze(1), kernel, padding=kernel_size//2)
        mask_dilated = (mask_dilated > 0).long()
        
        # Erode
        mask_eroded = F.max_pool2d(mask.float().unsqueeze(1), kernel_size, padding=kernel_size//2)
        
        # Boundary = dilated - eroded
        boundary = (mask_dilated - mask_eroded).squeeze(1) > 0
        return boundary


class DiceLoss(nn.Module):
    """Dice coefficient loss."""
    
    def __init__(self, smooth: float = 1.0, ignore_index: Optional[int] = None):
        super().__init__()
        self.smooth = smooth
        self.ignore_index = ignore_index
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            predictions: (B, C, H, W) logits
            targets: (B, H, W) ground truth labels
        """
        num_classes = predictions.size(1)
        total_loss = 0.0
        
        for c in range(num_classes):
            if c == self.ignore_index:
                continue
            
            # Extract binary problem
            target_c = (targets == c).float()
            pred_c = torch.sigmoid(predictions[:, c, :, :])
            
            # Dice loss
            intersection = torch.sum(pred_c * target_c)
            union = torch.sum(pred_c) + torch.sum(target_c)
            
            dice = 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)
            total_loss += dice
        
        return total_loss / max(num_classes - (1 if self.ignore_index is not None else 0), 1)


class CombinedLoss(nn.Module):
    """
    Combined loss for multi-task instance segmentation.
    Combines Lovász loss + Boundary loss + Dice loss
    """
    
    def __init__(
        self,
        lovasz_weight: float = 0.5,
        boundary_weight: float = 0.3,
        dice_weight: float = 0.2,
        num_classes: int = 2,
    ):
        super().__init__()
        self.lovasz_weight = lovasz_weight
        self.boundary_weight = boundary_weight
        self.dice_weight = dice_weight
        
        self.lovasz_loss = LovaszSoftmaxLoss(num_classes=num_classes)
        self.boundary_loss = BoundaryLoss(weight=boundary_weight)
        self.dice_loss = DiceLoss()
    
    def forward(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            predictions: Dict with 'mask', 'boundary', 'distance' predictions
            targets: (B, H, W) ground truth binary mask
        
        Returns:
            Dictionary with individual losses and total loss
        """
        # Main mask loss (Lovász)
        mask_pred = predictions['mask']
        lovasz_l = self.lovasz_loss(mask_pred, targets) * self.lovasz_weight
        
        # Boundary loss
        boundary_pred = predictions['boundary']
        boundary_l = self.boundary_loss(boundary_pred, targets) * self.boundary_weight
        
        # Dice loss
        dice_l = self.dice_loss(mask_pred, targets) * self.dice_weight
        
        # Total loss
        total_loss = lovasz_l + boundary_l + dice_l
        
        return {
            'total': total_loss,
            'lovasz': lovasz_l.detach(),
            'boundary': boundary_l.detach(),
            'dice': dice_l.detach(),
        }


if __name__ == "__main__":
    # Test losses
    print("Testing loss functions...")
    
    batch_size, channels, height, width = 2, 2, 256, 256
    
    # Create dummy data
    predictions = {
        'mask': torch.randn(batch_size, channels, height, width),
        'boundary': torch.randn(batch_size, 1, height, width),
        'distance': torch.randn(batch_size, 1, height, width),
    }
    targets = torch.randint(0, channels, (batch_size, height, width))
    
    # Test combined loss
    combined_loss = CombinedLoss(num_classes=channels)
    losses = combined_loss(predictions, targets)
    
    print(f"Total loss: {losses['total'].item():.4f}")
    print(f"Lovász loss: {losses['lovasz'].item():.4f}")
    print(f"Boundary loss: {losses['boundary'].item():.4f}")
    print(f"Dice loss: {losses['dice'].item():.4f}")
    
    print("\n✓ Loss functions test passed!")
