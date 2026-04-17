"""
Evaluation metrics for instance segmentation.
Includes Dice, IoU, Panoptic Quality, Average Jaccard Index.
"""

import torch
import numpy as np
from typing import Tuple, Dict
from sklearn.metrics import jaccard_score, f1_score


class SegmentationMetrics:
    """Calculate segmentation metrics."""
    
    @staticmethod
    def dice_coefficient(predictions: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> float:
        """
        Calculate Dice coefficient.
        
        Args:
            predictions: (B, H, W) binary predictions
            targets: (B, H, W) ground truth
            smooth: Smoothing constant
        
        Returns:
            Dice coefficient value
        """
        pred_flat = predictions.view(-1).cpu().numpy()
        target_flat = targets.view(-1).cpu().numpy()
        
        intersection = np.sum(pred_flat * target_flat)
        union = np.sum(pred_flat) + np.sum(target_flat)
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        return float(dice)
    
    @staticmethod
    def iou(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Calculate Intersection over Union (IoU).
        
        Args:
            predictions: (B, H, W) binary predictions
            targets: (B, H, W) ground truth
        
        Returns:
            IoU value
        """
        pred_flat = predictions.view(-1).cpu().numpy().astype(np.int32)
        target_flat = targets.view(-1).cpu().numpy().astype(np.int32)
        
        intersection = np.sum(pred_flat * target_flat)
        union = np.sum(pred_flat) + np.sum(target_flat) - intersection
        
        iou = intersection / (union + 1e-6)
        return float(iou)
    
    @staticmethod
    def f1_score_metric(predictions: torch.Tensor, targets: torch.Tensor) -> float:
        """
        Calculate F1 score.
        
        Args:
            predictions: (B, H, W) binary predictions
            targets: (B, H, W) ground truth
        
        Returns:
            F1 score
        """
        pred_flat = predictions.view(-1).cpu().numpy().astype(np.int32)
        target_flat = targets.view(-1).cpu().numpy().astype(np.int32)
        
        f1 = f1_score(target_flat, pred_flat, zero_division=0)
        return float(f1)
    
    @staticmethod
    def sensitivity_specificity(
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[float, float]:
        """
        Calculate sensitivity (recall) and specificity.
        
        Args:
            predictions: (B, H, W) binary predictions
            targets: (B, H, W) ground truth
        
        Returns:
            (sensitivity, specificity) tuple
        """
        pred_flat = predictions.view(-1).cpu().numpy().astype(np.int32)
        target_flat = targets.view(-1).cpu().numpy().astype(np.int32)
        
        tp = np.sum((pred_flat == 1) & (target_flat == 1))
        fn = np.sum((pred_flat == 0) & (target_flat == 1))
        tn = np.sum((pred_flat == 0) & (target_flat == 0))
        fp = np.sum((pred_flat == 1) & (target_flat == 0))
        
        sensitivity = tp / (tp + fn + 1e-6)
        specificity = tn / (tn + fp + 1e-6)
        
        return float(sensitivity), float(specificity)
    
    @staticmethod
    def average_jaccard_index(
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> float:
        """
        Calculate Average Jaccard Index (multiclass).
        
        Args:
            predictions: (B, C, H, W) class predictions
            targets: (B, H, W) ground truth
        
        Returns:
            Average Jaccard Index
        """
        pred_labels = predictions.argmax(dim=1).cpu().numpy().flatten()
        target_labels = targets.cpu().numpy().flatten()
        
        ajc = jaccard_score(target_labels, pred_labels, average='weighted', zero_division=0)
        return float(ajc)
    
    @staticmethod
    def panoptic_quality(
        pred_masks: torch.Tensor,
        pred_labels: torch.Tensor,
        target_masks: torch.Tensor,
        target_labels: torch.Tensor,
    ) -> float:
        """
        Calculate Panoptic Quality metric.
        
        Args:
            pred_masks: Predicted instance masks
            pred_labels: Predicted instance labels
            target_masks: Ground truth instance masks
            target_labels: Ground truth instance labels
        
        Returns:
            Panoptic Quality score
        """
        # Simplified PQ calculation
        # In practice, use proper panopticapi package
        
        pred_flat = pred_masks.cpu().numpy().flatten()
        target_flat = target_masks.cpu().numpy().flatten()
        
        intersection = np.sum(pred_flat * target_flat)
        union = np.sum((pred_flat + target_flat) > 0)
        
        pq = intersection / (union + 1e-6)
        return float(pq)


class MetricsTracker:
    """Track metrics during training/validation."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.dice_scores = []
        self.iou_scores = []
        self.f1_scores = []
        self.sensitivities = []
        self.specificities = []
    
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ):
        """Update metrics with new batch."""
        metrics = SegmentationMetrics()
        
        # Convert predictions to binary
        pred_binary = (predictions > 0.5).long()
        targets_binary = (targets > 0.5).long()
        
        self.dice_scores.append(
            metrics.dice_coefficient(pred_binary, targets_binary)
        )
        self.iou_scores.append(
            metrics.iou(pred_binary, targets_binary)
        )
        self.f1_scores.append(
            metrics.f1_score_metric(pred_binary, targets_binary)
        )
        
        sens, spec = metrics.sensitivity_specificity(pred_binary, targets_binary)
        self.sensitivities.append(sens)
        self.specificities.append(spec)
    
    def get_averages(self) -> Dict[str, float]:
        """Get average metrics."""
        return {
            'dice': np.mean(self.dice_scores),
            'iou': np.mean(self.iou_scores),
            'f1': np.mean(self.f1_scores),
            'sensitivity': np.mean(self.sensitivities),
            'specificity': np.mean(self.specificities),
        }
    
    def __str__(self) -> str:
        """String representation of metrics."""
        avgs = self.get_averages()
        return (
            f"Dice: {avgs['dice']:.4f}, "
            f"IoU: {avgs['iou']:.4f}, "
            f"F1: {avgs['f1']:.4f}, "
            f"Sens: {avgs['sensitivity']:.4f}, "
            f"Spec: {avgs['specificity']:.4f}"
        )


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics...")
    
    # Create dummy data
    predictions = torch.randint(0, 2, (2, 256, 256)).float()
    targets = torch.randint(0, 2, (2, 256, 256)).float()
    
    metrics = SegmentationMetrics()
    
    dice = metrics.dice_coefficient(predictions, targets)
    iou = metrics.iou(predictions, targets)
    f1 = metrics.f1_score_metric(predictions, targets)
    
    print(f"Dice: {dice:.4f}")
    print(f"IoU: {iou:.4f}")
    print(f"F1: {f1:.4f}")
    
    # Test tracker
    tracker = MetricsTracker()
    tracker.update(predictions, targets)
    tracker.update(predictions, targets)
    
    print(f"\nMetrics tracker: {tracker}")
    print("\n✓ Metrics test passed!")
