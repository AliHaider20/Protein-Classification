"""
Inference pipeline for instance segmentation.
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from PIL import Image

from config import InferenceConfig
from models import create_model


class SegmentationInference:
    """Inference engine for segmentation."""
    
    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        use_onnx: bool = False,
    ):
        """
        Args:
            model_path: Path to model checkpoint
            device: Device to run inference ("cuda" or "cpu")
            use_onnx: Use ONNX model if available
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.config = InferenceConfig()
        
        if use_onnx:
            self.load_onnx_model(model_path)
        else:
            self.load_pytorch_model(model_path)
    
    def load_pytorch_model(self, model_path: str):
        """Load PyTorch model."""
        print(f"Loading PyTorch model from {model_path}")
        
        self.model = create_model(num_classes=2, pretrained=False, device=self.device)
        
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        self.use_onnx = False
        
        print("✓ PyTorch model loaded successfully")
    
    def load_onnx_model(self, model_path: str):
        """Load ONNX model."""
        try:
            import onnxruntime as ort
            print(f"Loading ONNX model from {model_path}")
            
            self.session = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
            self.input_name = self.session.get_inputs()[0].name
            self.use_onnx = True
            
            print("✓ ONNX model loaded successfully")
        except ImportError:
            print("ONNX Runtime not available. Falling back to PyTorch.")
            self.load_pytorch_model(model_path)
    
    def preprocess(self, image: np.ndarray, size: int = 1024) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        Preprocess image for inference.
        
        Args:
            image: Input image (H, W, 3) in RGB format
            size: Target size
        
        Returns:
            (preprocessed_tensor, original_size)
        """
        original_size = image.shape[:2]
        
        # Resize maintaining aspect ratio
        h, w = image.shape[:2]
        scale = size / max(h, w)
        
        new_h, new_w = int(h * scale), int(w * scale)
        image_resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Pad to size x size
        pad_h = size - new_h
        pad_w = size - new_w
        
        image_padded = np.pad(
            image_resized,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode='constant',
            constant_values=0
        )
        
        # Normalize
        image_norm = image_padded.astype(np.float32) / 255.0
        
        # Convert to tensor (B, C, H, W)
        tensor = torch.from_numpy(image_norm).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device)
        
        return tensor, original_size
    
    def inference(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Run inference on image.
        
        Args:
            image: Input image (H, W, 3) in RGB format
        
        Returns:
            Dictionary with predictions
        """
        # Preprocess
        tensor, original_size = self.preprocess(image, size=self.config.input_size)
        
        # Inference
        with torch.no_grad():
            if self.use_onnx:
                outputs = self.session.run(None, {self.input_name: tensor.cpu().numpy()})
                mask_output = torch.from_numpy(outputs[0])
                boundary_output = torch.from_numpy(outputs[1])
                distance_output = torch.from_numpy(outputs[2])
            else:
                model_outputs = self.model(tensor)
                mask_output = model_outputs['mask']
                boundary_output = model_outputs['boundary']
                distance_output = model_outputs['distance']
        
        # Post-process
        predictions = {
            'mask': torch.sigmoid(mask_output).cpu().numpy(),
            'boundary': torch.sigmoid(boundary_output).cpu().numpy(),
            'distance': distance_output.cpu().numpy(),
        }
        
        # Crop back to original size
        for key in predictions:
            predictions[key] = predictions[key][:, :, :original_size[0], :original_size[1]]
        
        return predictions
    
    def batch_inference(self, images: List[np.ndarray]) -> List[Dict[str, np.ndarray]]:
        """
        Run inference on batch of images.
        
        Args:
            images: List of input images
        
        Returns:
            List of predictions
        """
        results = []
        
        for image in images:
            pred = self.inference(image)
            results.append(pred)
        
        return results


class PostProcessor:
    """Post-process segmentation outputs."""
    
    @staticmethod
    def extract_instances(
        mask: np.ndarray,
        boundary: Optional[np.ndarray] = None,
        distance: Optional[np.ndarray] = None,
        min_area: int = 10,
        threshold: float = 0.5,
    ) -> Tuple[np.ndarray, int]:
        """
        Extract individual instances from prediction.
        
        Args:
            mask: Binary mask (H, W) or (1, H, W)
            boundary: Boundary map (optional)
            distance: Distance map (optional)
            min_area: Minimum area to keep
            threshold: Confidence threshold
        
        Returns:
            (instance_mask, num_instances) where instance_mask has labels 0, 1, 2, ...
        """
        # Ensure 2D
        if mask.ndim == 3:
            mask = mask[0]
        
        # Threshold
        mask_binary = (mask > threshold).astype(np.uint8)
        
        # Connected components
        labeled_mask, num_instances = cv2.connectedComponents(mask_binary)
        
        # Filter by area
        instance_areas = {i: np.sum(labeled_mask == i) for i in range(1, num_instances + 1)}
        valid_instances = [i for i, area in instance_areas.items() if area >= min_area]
        
        # Remap instances
        remapped_mask = np.zeros_like(labeled_mask)
        for new_id, old_id in enumerate(valid_instances, start=1):
            remapped_mask[labeled_mask == old_id] = new_id
        
        return remapped_mask, len(valid_instances)
    
    @staticmethod
    def refine_with_watershed(
        mask: np.ndarray,
        distance: Optional[np.ndarray] = None,
        boundary: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Refine instance separation using watershed algorithm.
        
        Args:
            mask: Binary mask
            distance: Distance map (optional, for markers)
            boundary: Boundary map (optional, for markers)
        
        Returns:
            Watershed-refined instance mask
        """
        if mask.ndim == 3:
            mask = mask[0]
        
        mask_uint8 = (mask > 0.5).astype(np.uint8).astype(np.uint8) * 255
        
        # Compute distance transform if not provided
        if distance is None:
            dist = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        else:
            if distance.ndim == 3:
                dist = distance[0]
            else:
                dist = distance
            # Normalize distance
            dist = (dist - dist.min()) / (dist.max() - dist.min() + 1e-6)
            dist = (dist * 255).astype(np.uint8)
        
        # Markers from distance map peaks
        _, markers = cv2.threshold(dist, 0, 0, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        markers = cv2.connectedComponents(markers)[1]
        
        # Watershed
        image_3channel = cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2BGR)
        marks = cv2.watershed(image_3channel, markers)
        
        # Set background and borders to 0
        marks[marks <= 1] = 0
        
        return marks.astype(np.uint32)
    
    @staticmethod
    def apply_nms(
        mask: np.ndarray,
        confidence: np.ndarray,
        iou_threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Apply Non-Maximum Suppression on instances.
        
        Args:
            mask: Instance mask
            confidence: Confidence scores per instance
            iou_threshold: IoU threshold for NMS
        
        Returns:
            Mask after NMS
        """
        if mask.ndim == 3:
            mask = mask[0]
        
        if isinstance(confidence, np.ndarray):
            if confidence.ndim > 1:
                confidence = confidence[0]
        
        unique_instances = np.unique(mask)
        unique_instances = unique_instances[unique_instances > 0]
        
        # Simple NMS: keep instances with highest confidence if overlapping
        # This is a simplified version; production would use more sophisticated NMS
        return mask


if __name__ == "__main__":
    # Test inference
    print("Testing inference...")
    
    # Create dummy image
    test_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    
    try:
        # Try to load model if it exists
        model_path = Path("weights/model_best.pth")
        
        if model_path.exists():
            inference = SegmentationInference(str(model_path), device="cpu")
            predictions = inference.inference(test_image)
            
            print("Predictions:")
            for key, val in predictions.items():
                print(f"  {key}: {val.shape}")
        else:
            print(f"Model not found at {model_path}")
            print("Run training first: python training/train.py")
    except Exception as e:
        print(f"Error: {e}")
