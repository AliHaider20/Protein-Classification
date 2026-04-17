"""
Unified dataloader for all cell/nucleus segmentation datasets.
Handles multiple dataset formats and provides consistent interface.
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split
from pathlib import Path
from PIL import Image
from typing import Tuple, Optional, List
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

from config import DATA_ROOT, TrainConfig, DATASETS
from data.dataset_utils import get_loader, DatasetLoader


class SegmentationDataset(Dataset):
    """Unified dataset for segmentation tasks across multiple sources."""
    
    def __init__(
        self,
        image_paths: List[Path],
        mask_paths: List[Path],
        dataset_name: str,
        transform: Optional[A.Compose] = None,
        size: int = 1024,
    ):
        """
        Args:
            image_paths: List of image file paths
            mask_paths: List of mask file paths
            dataset_name: Name of the dataset
            transform: Albumentations transform pipeline
            size: Input image size
        """
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.dataset_name = dataset_name
        self.transform = transform
        self.size = size
        
        # Get appropriate loader for the dataset
        loader_class = get_loader(dataset_name)
        self.loader = loader_class(Path())
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Load and return image and mask."""
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]
        
        # Load image
        image = self._load_image(img_path)
        
        # Load mask
        mask = self._load_mask(mask_path)
        
        # Ensure same size
        image, mask = self._resize_pair(image, mask, self.size)
        
        # Normalize image to 0-1 if needed
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0
        else:
            image = image.astype(np.float32)
        
        # Ensure mask is binary 0-1
        mask = (mask > 0).astype(np.uint8)
        
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
        else:
            # Minimal transform: convert to tensor
            image = torch.from_numpy(image).float()
            mask = torch.from_numpy(mask).long()
        
        return image, mask
    
    def _load_image(self, path: Path) -> np.ndarray:
        """Load image with auto-format detection."""
        if path.suffix.lower() in ['.tif', '.tiff']:
            img = cv2.imread(str(path), cv2.IMREAD_ANYCOLOR)
            if img is None:
                img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = np.array(Image.open(path))
        
        # Handle grayscale -> RGB
        if len(img.shape) == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[-1] == 4:  # RGBA
            img = img[:, :, :3]
        
        return img
    
    def _load_mask(self, path: Path) -> np.ndarray:
        """Load mask with auto-format detection."""
        if path.suffix.lower() == '.npy':
            # Cellpose format
            mask = np.load(path)
            # Convert instance map to binary
            mask = (mask > 0).astype(np.uint8)
        elif path.suffix.lower() == '.json':
            # CoNIC/PanNuke format
            mask = self.loader.load_mask_from_json(path)
            mask = (mask > 0).astype(np.uint8)
        else:
            # Standard image format
            mask = np.array(Image.open(path))
        
        # Ensure 2D
        if len(mask.shape) == 3:
            mask = mask[:, :, 0]
        
        return mask
    
    @staticmethod
    def _resize_pair(image: np.ndarray, mask: np.ndarray, size: int) -> Tuple[np.ndarray, np.ndarray]:
        """Resize image and mask to same size."""
        # Resize to maintain aspect ratio, then pad
        h, w = image.shape[:2]
        scale = size / max(h, w)
        
        new_h, new_w = int(h * scale), int(w * scale)
        
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        
        # Pad to size x size
        pad_h = size - new_h
        pad_w = size - new_w
        
        image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0) if len(image.shape) == 3 else (0, 0)), mode='constant')
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)), mode='constant')
        
        return image, mask


class MultiDatasetLoader:
    """Load and combine multiple segmentation datasets."""
    
    def __init__(self, dataset_names: Optional[List[str]] = None):
        """
        Args:
            dataset_names: List of dataset names to load. If None, load all.
        """
        self.dataset_names = dataset_names or list(DATASETS.keys())
        self.datasets = {}
        self.image_mask_pairs = {}
    
    def load_dataset(self, dataset_name: str) -> bool:
        """Load a single dataset."""
        try:
            dataset_path = DATA_ROOT / dataset_name
            if not dataset_path.exists():
                print(f"⚠ Dataset not found: {dataset_path}")
                return False
            
            # Get loader
            loader_class = get_loader(dataset_name)
            loader = loader_class(dataset_path)
            
            # Load image-mask pairs
            pairs = loader.load_image_mask_pairs()
            
            if not pairs:
                print(f"⚠ No image-mask pairs found for {dataset_name}")
                return False
            
            self.image_mask_pairs[dataset_name] = pairs
            print(f"✓ Loaded {dataset_name}: {len(pairs)} images")
            
            return True
        except Exception as e:
            print(f"✗ Error loading {dataset_name}: {e}")
            return False
    
    def load_all_datasets(self) -> int:
        """Load all configured datasets."""
        print("Loading datasets...")
        loaded_count = 0
        
        for dataset_name in self.dataset_names:
            if self.load_dataset(dataset_name):
                loaded_count += 1
        
        print(f"✓ Successfully loaded {loaded_count}/{len(self.dataset_names)} datasets")
        return loaded_count
    
    def get_combined_dataset(
        self,
        transform: Optional[A.Compose] = None,
        size: int = 1024,
    ) -> ConcatDataset:
        """Get combined dataset of all loaded datasets."""
        dataset_list = []
        
        for dataset_name, pairs in self.image_mask_pairs.items():
            image_paths = [p[0] for p in pairs]
            mask_paths = [p[1] for p in pairs]
            
            ds = SegmentationDataset(
                image_paths,
                mask_paths,
                dataset_name,
                transform=transform,
                size=size,
            )
            dataset_list.append(ds)
        
        return ConcatDataset(dataset_list)
    
    def get_dataloaders(
        self,
        batch_size: int = 4,
        num_workers: int = 4,
        train_split: float = 0.7,
        val_split: float = 0.15,
        transform_train: Optional[A.Compose] = None,
        transform_val: Optional[A.Compose] = None,
        size: int = 1024,
    ) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Get train, val, test dataloaders."""
        # Get combined dataset
        combined_dataset = self.get_combined_dataset(
            transform=transform_train,
            size=size,
        )
        
        total_size = len(combined_dataset)
        train_size = int(total_size * train_split)
        val_size = int(total_size * val_split)
        test_size = total_size - train_size - val_size
        
        train_ds, val_ds, test_ds = random_split(
            combined_dataset,
            [train_size, val_size, test_size],
        )
        
        # Create dataloaders
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            pin_memory=True,
            drop_last=True,
        )
        
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
        )
        
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            pin_memory=True,
        )
        
        return train_loader, val_loader, test_loader


def get_augmentation_transforms(
    image_size: int = 1024,
    train: bool = True,
):
    """Get augmentation transforms for training or validation."""
    if train:
        return A.Compose([
            A.RandomCrop(image_size, image_size, always_apply=False, p=0.5),
            A.Resize(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Rotate(limit=15, p=0.5),
            A.ElasticTransform(p=0.3),
            A.GaussNoise(p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ], bbox_params=None)
    else:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])


if __name__ == "__main__":
    # Test dataloader
    print("Testing MultiDatasetLoader...")
    
    loader = MultiDatasetLoader()
    loaded = loader.load_all_datasets()
    
    if loaded > 0:
        print(f"\nCreating dataloaders...")
        transform_train = get_augmentation_transforms(train=True)
        transform_val = get_augmentation_transforms(train=False)
        
        try:
            train_dl, val_dl, test_dl = loader.get_dataloaders(
                batch_size=2,
                num_workers=0,
                transform_train=transform_train,
                transform_val=transform_val,
            )
            
            print(f"Train batches: {len(train_dl)}")
            print(f"Val batches: {len(val_dl)}")
            print(f"Test batches: {len(test_dl)}")
            
            # Get one batch
            image, mask = next(iter(train_dl))
            print(f"\nBatch shapes:")
            print(f"  Image: {image.shape}")
            print(f"  Mask: {mask.shape}")
        except Exception as e:
            print(f"Error creating dataloaders: {e}")
