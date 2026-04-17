"""
Dataset utilities for handling multiple segmentation dataset formats.
Supports different annotation formats: JSON, PNG masks, RLE, etc.
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, List
from PIL import Image
import cv2


class DatasetLoader:
    """Base class for loading different dataset formats."""
    
    def __init__(self, dataset_root: Path):
        self.root = Path(dataset_root)
    
    def load_image_mask_pairs(self) -> List[Tuple[Path, Path]]:
        """Load image-mask pairs. Override in subclasses."""
        raise NotImplementedError
    
    @staticmethod
    def mask_to_instance_labels(mask: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Convert mask to instance labels (1, 2, 3, ..., N).
        Returns labeled mask and number of instances.
        """
        labeled_mask, num_instances = cv2.connectedComponents(mask.astype(np.uint8))
        return labeled_mask, num_instances
    
    @staticmethod
    def create_boundary_map(mask: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """Create boundary map from instance mask."""
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
        boundary = mask.astype(np.uint8) - eroded
        return boundary
    
    @staticmethod
    def create_distance_map(mask: np.ndarray) -> np.ndarray:
        """Create Euclidean distance map from mask."""
        dist_transform = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # Normalize to 0-1
        dist_transform = dist_transform / (dist_transform.max() + 1e-6)
        return dist_transform


class CellposeLoader(DatasetLoader):
    """Loader for Cellpose dataset format."""
    
    def load_image_mask_pairs(self) -> List[Tuple[Path, Path]]:
        """Cellpose has _img.png and _seg.npy files."""
        pairs = []
        for img_path in sorted(self.root.glob("*_img.png")):
            mask_path = img_path.parent / img_path.name.replace("_img.png", "_seg.npy")
            if mask_path.exists():
                pairs.append((img_path, mask_path))
        return pairs
    
    @staticmethod
    def load_mask(mask_path: Path) -> np.ndarray:
        """Load Cellpose .npy mask."""
        return np.load(mask_path)


class TissueNetLoader(DatasetLoader):
    """Loader for TissueNet dataset format."""
    
    def load_image_mask_pairs(self) -> List[Tuple[Path, Path]]:
        """TissueNet typically has separate image and mask directories."""
        pairs = []
        img_dir = self.root / "images"
        mask_dir = self.root / "masks"
        
        if img_dir.exists() and mask_dir.exists():
            for img_path in sorted(img_dir.glob("*.tif")) + sorted(img_dir.glob("*.png")):
                mask_path = mask_dir / img_path.name.replace('.tif', '.png')
                if mask_path.exists():
                    pairs.append((img_path, mask_path))
        return pairs


class ConicPanNukeLoader(DatasetLoader):
    """Loader for CoNIC and PanNuke dataset formats."""
    
    def load_image_mask_pairs(self) -> List[Tuple[Path, Path]]:
        """
        CoNIC and PanNuke have .json annotation files.
        Each image has a corresponding .json with instance masks.
        """
        pairs = []
        for json_path in sorted(self.root.glob("*.json")):
            img_name = json_path.stem
            # Try multiple image extensions
            img_path = None
            for ext in ['.png', '.jpg', '.tif']:
                candidate = json_path.parent / (img_name + ext)
                if candidate.exists():
                    img_path = candidate
                    break
            
            if img_path:
                pairs.append((img_path, json_path))
        return pairs
    
    @staticmethod
    def load_mask_from_json(json_path: Path) -> np.ndarray:
        """Load instance mask from JSON annotation."""
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # Assuming JSON has 'inst_map' field with instance labels
        if 'inst_map' in data:
            mask = np.array(data['inst_map'], dtype=np.uint32)
        elif 'instances' in data:
            # Alternative format: list of instance polygons/masks
            mask = ConicPanNukeLoader._polygons_to_mask(data['instances'])
        else:
            raise ValueError(f"Unknown JSON format: {json_path}")
        
        return mask
    
    @staticmethod
    def _polygons_to_mask(instances: List, height: int = 256, width: int = 256) -> np.ndarray:
        """Convert polygon instances to mask."""
        mask = np.zeros((height, width), dtype=np.uint32)
        for inst_id, instance in enumerate(instances, 1):
            if 'contour' in instance:
                pts = np.array(instance['contour'], dtype=np.int32)
                cv2.drawContours(mask, [pts], 0, inst_id, -1)
        return mask


class GenericMaskLoader(DatasetLoader):
    """Generic loader for datasets with image-mask pairs."""
    
    def load_image_mask_pairs(self) -> List[Tuple[Path, Path]]:
        """Generic approach: look for images and corresponding masks."""
        pairs = []
        
        # Search patterns
        img_extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
        
        for ext in img_extensions:
            for img_path in sorted(self.root.rglob(ext)):
                # Look for mask with same name
                potential_masks = [
                    img_path.parent / (img_path.stem + '_mask.png'),
                    img_path.parent / (img_path.stem + '_seg.png'),
                    img_path.parent / 'masks' / (img_path.stem + '.png'),
                ]
                
                for mask_path in potential_masks:
                    if mask_path.exists():
                        pairs.append((img_path, mask_path))
                        break
        
        return pairs


def get_loader(dataset_name: str) -> DatasetLoader:
    """Factory function to get appropriate loader for dataset."""
    loaders = {
        'cellpose_cyto2': CellposeLoader,
        'cellpose_nuclei': CellposeLoader,
        'tissuenet': TissueNetLoader,
        'livecell': GenericMaskLoader,
        'conic': ConicPanNukeLoader,
        'panukey': ConicPanNukeLoader,
        'nuinsseg': GenericMaskLoader,
        'bccd': GenericMaskLoader,
        'lynsec': GenericMaskLoader,
        'neurips2022': GenericMaskLoader,
        'omnipose': CellposeLoader,
        'yeaz': GenericMaskLoader,
        'deepbacs': GenericMaskLoader,
        'monuseg': GenericMaskLoader,
        'monusac': GenericMaskLoader,
        'cryonuseg': GenericMaskLoader,
        'cpm_tnbc': GenericMaskLoader,
        'ihc_tma': GenericMaskLoader,
    }
    
    return loaders.get(dataset_name, GenericMaskLoader)


if __name__ == "__main__":
    # Test loader
    from config import DATA_ROOT
    
    dataset_path = DATA_ROOT / "cellpose_nuclei"
    if dataset_path.exists():
        loader = CellposeLoader(dataset_path)
        pairs = loader.load_image_mask_pairs()
        print(f"Found {len(pairs)} image-mask pairs")
