"""
Configuration for Cell & Nucleus Instance Segmentation Project
All 18 cell/nucleus/bacteria segmentation datasets
"""

import os
from pathlib import Path

# ==================== PROJECT PATHS ====================
PROJECT_ROOT = Path(__file__).parent
DATA_ROOT = PROJECT_ROOT / "data" / "datasets"
WEIGHTS_ROOT = PROJECT_ROOT / "weights"
LOGS_ROOT = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for dir_path in [DATA_ROOT, WEIGHTS_ROOT, LOGS_ROOT]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ==================== DATASET CONFIGURATIONS ====================
DATASETS = {
    # High-value fluorescence & cell datasets
    "cellpose_cyto2": {
        "name": "Cellpose (cyto2)",
        "type": "fluorescence",
        "url": "https://cellpose.org/dataset",
        "images": 796,
        "description": "Varied cells, fluorescence",
        "split": 0.8,
    },
    "cellpose_nuclei": {
        "name": "Cellpose Nuclei",
        "type": "fluorescence",
        "url": "https://cellpose.org/dataset",
        "images": 1025,
        "description": "Cell nuclei, fluorescence",
        "split": 0.8,
    },
    "tissuenet": {
        "name": "TissueNet",
        "type": "fluorescence",
        "url": "https://datasets.deepcell.org/data",
        "images": 2601,
        "description": "Whole cells, 6 tissue types",
        "split": 0.8,
    },
    "livecell": {
        "name": "LiveCell",
        "type": "phase_contrast",
        "url": "https://sartorius-research.github.io/livecell/",
        "images": 3188,
        "description": "8 live cell lines",
        "split": 0.8,
    },
    # Medium-value datasets
    "nuinsseg": {
        "name": "NuInsSeg",
        "type": "he",
        "url": "https://kaggle.com/datasets",
        "images": 665,
        "description": "Nuclei, 31 human/mouse organs (H&E)",
        "split": 0.8,
    },
    "bccd": {
        "name": "BCCD",
        "type": "bright_field",
        "url": "https://kaggle.com/datasets",
        "images": 1169,
        "description": "Blood cells",
        "split": 0.8,
    },
    "lynsec": {
        "name": "LynSec",
        "type": "he",
        "url": "https://zenodo.org",
        "images": 616,
        "description": "Lymphoma nuclei (H&E)",
        "split": 0.8,
    },
    "conic": {
        "name": "CoNIC",
        "type": "he",
        "url": "https://kaggle.com/datasets",
        "images": 3863,
        "description": "Nuclei + classification, multiple organs (H&E)",
        "split": 0.8,
    },
    "panukey": {
        "name": "PanNuke",
        "type": "he",
        "url": "https://warwick.ac.uk",
        "images": 6053,
        "description": "Cancer nuclei, 19 tissue types (H&E)",
        "split": 0.8,
    },
    "neurips2022": {
        "name": "NeurIPS 2022",
        "type": "multimodal",
        "url": "https://grand-challenge.org",
        "images": 504,
        "description": "Multimodal cells (Fluorescence + Phase)",
        "split": 0.8,
    },
    # Smaller specialized datasets
    "omnipose": {
        "name": "Omnipose",
        "type": "bacteria",
        "url": "https://github.com/kevinjohncutler/omnipose",
        "images": 392,
        "description": "Bacteria segmentation",
        "split": 0.8,
    },
    "yeaz": {
        "name": "YeaZ",
        "type": "yeast",
        "url": "https://github.com/rahi-lab/YeaZ-GUI",
        "images": 245,
        "description": "Yeast cells",
        "split": 0.8,
    },
    "deepbacs": {
        "name": "DeepBacs",
        "type": "bacteria",
        "url": "https://github.com/rahi-lab/DeepBacs",
        "images": 155,
        "description": "Bacteria (3 species)",
        "split": 0.8,
    },
    "monuseg": {
        "name": "MoNuSeg",
        "type": "he",
        "url": "https://grand-challenge.org/challenges/monuseg",
        "images": 37,
        "description": "Nuclei, multi-organ (H&E)",
        "split": 0.8,
    },
    "monusac": {
        "name": "MoNuSAC 2020",
        "type": "he",
        "url": "https://grand-challenge.org",
        "images": 209,
        "description": "Nuclei + classification, 4 organs (H&E)",
        "split": 0.8,
    },
    "cryonuseg": {
        "name": "CryoNuSeg",
        "type": "he",
        "url": "https://kaggle.com/datasets",
        "images": 30,
        "description": "Nuclei, 10 human organs (H&E) - Cryo",
        "split": 0.8,
    },
    "cpm_tnbc": {
        "name": "CPM 15+17 & TNBC",
        "type": "he",
        "url": "https://drive.google.com",
        "images": 97,
        "description": "Brain & breast cancer nuclei (H&E)",
        "split": 0.8,
    },
    "ihc_tma": {
        "name": "IHC TMA",
        "type": "ihc",
        "url": "https://zenodo.org",
        "images": 195,
        "description": "Lung cancer (TMA sections)",
        "split": 0.8,
    },
}

# ==================== TRAINING CONFIGURATION ====================
class TrainConfig:
    # Model
    input_size = 1024
    backbone = "resnet50"
    pretrained = True
    num_classes = 2  # foreground/background initially, refined per-instance
    
    # Training
    batch_size = 4  # Reduced for 1024x1024 images
    num_epochs = 100
    learning_rate = 1e-4
    weight_decay = 1e-5
    
    # Validation
    val_split = 0.15
    test_split = 0.05
    
    # Loss weights
    loss_weights = {
        "lovasz": 0.5,
        "boundary": 0.3,
        "dice": 0.2,
    }
    
    # Data augmentation
    augmentation = {
        "horizontal_flip": 0.5,
        "vertical_flip": 0.5,
        "rotation": 15,
        "brightness": 0.2,
        "contrast": 0.2,
        "elastic_transform": True,
        "mixup": False,
    }
    
    # Device
    device = "cuda"  # cuda or cpu
    num_workers = 4
    pin_memory = True
    
    # Checkpointing
    save_interval = 5  # epochs
    early_stopping_patience = 20
    
    # Paths
    checkpoint_dir = WEIGHTS_ROOT
    log_dir = LOGS_ROOT

# ==================== INFERENCE CONFIGURATION ====================
class InferenceConfig:
    # Model
    model_path = WEIGHTS_ROOT / "model_best.pth"
    onnx_path = WEIGHTS_ROOT / "model_best.onnx"
    
    # Inference
    input_size = 1024
    use_onnx = False  # Set to True for ONNX inference
    device = "cuda"
    
    # Post-processing
    confidence_threshold = 0.5
    min_mask_area = 10  # pixels
    nms_threshold = 0.5
    
    # Batch inference
    batch_size = 8

# ==================== API CONFIGURATION ====================
class APIConfig:
    host = "0.0.0.0"
    port = 8000
    workers = 4
    reload = False
    max_upload_size = 50 * 1024 * 1024  # 50 MB

# ==================== UTILITIES ====================
def get_dataset_path(dataset_name: str) -> Path:
    """Get path for a specific dataset."""
    return DATA_ROOT / dataset_name

def list_all_datasets() -> list:
    """List all configured datasets."""
    return list(DATASETS.keys())

def get_total_images() -> int:
    """Get total number of images across all datasets."""
    return sum(ds["images"] for ds in DATASETS.values())

if __name__ == "__main__":
    print(f"Total datasets: {len(DATASETS)}")
    print(f"Total images: {get_total_images()}")
    print(f"\nDataset breakdown:")
    for name, cfg in DATASETS.items():
        print(f"  {cfg['name']}: {cfg['images']} images ({cfg['type']})")
