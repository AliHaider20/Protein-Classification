"""
Download and setup all 18 cell/nucleus segmentation datasets.
Handles different sources: GitHub, Kaggle, Zenodo, etc.
"""

import os
import sys
import gdown
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm
from typing import Optional

# Try to import kaggle for Kaggle datasets
try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    KAGGLE_AVAILABLE = True
except:
    KAGGLE_AVAILABLE = False

# Add parent directory to path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import DATA_ROOT, DATASETS


class DatasetDownloader:
    """Handle downloading datasets from various sources."""
    
    @staticmethod
    def download_from_github(repo_url: str, output_dir: Path, branch: str = "main") -> bool:
        """Download dataset from GitHub repository."""
        try:
            # Extract repo info
            parts = repo_url.rstrip('/').split('/')
            owner, repo = parts[-2], parts[-1].replace('.git', '')
            
            # Create archive URL for GitHub
            zip_url = f"https://github.com/{owner}/{repo}/archive/refs/heads/{branch}.zip"
            
            print(f"Downloading from GitHub: {zip_url}")
            zip_path = output_dir.parent / f"{repo}.zip"
            
            response = requests.get(zip_url, stream=True)
            total_size = int(response.headers.get('content-length', 0))
            
            with open(zip_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            # Extract
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(output_dir)
            
            zip_path.unlink()
            return True
        except Exception as e:
            print(f"Error downloading from GitHub: {e}")
            return False
    
    @staticmethod
    def download_from_zenodo(record_id: str, output_dir: Path) -> bool:
        """Download dataset from Zenodo."""
        try:
            zenodo_url = f"https://zenodo.org/api/records/{record_id}"
            response = requests.get(zenodo_url)
            data = response.json()
            
            output_dir.mkdir(parents=True, exist_ok=True)
            
            for file_info in data.get('files', []):
                file_url = file_info['links']['self']
                file_name = file_info['key']
                
                print(f"Downloading: {file_name}")
                file_path = output_dir / file_name
                
                response = requests.get(file_url, stream=True)
                total_size = int(response.headers.get('content-length', 0))
                
                with open(file_path, 'wb') as f:
                    with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                            pbar.update(len(chunk))
            
            return True
        except Exception as e:
            print(f"Error downloading from Zenodo: {e}")
            return False
    
    @staticmethod
    def download_from_kaggle(dataset_name: str, output_dir: Path) -> bool:
        """Download dataset from Kaggle."""
        if not KAGGLE_AVAILABLE:
            print("Kaggle API not available. Install with: pip install kaggle")
            return False
        
        try:
            api = KaggleApi()
            api.authenticate()
            
            output_dir.mkdir(parents=True, exist_ok=True)
            api.dataset_download_files(dataset_name, path=output_dir, unzip=True)
            
            return True
        except Exception as e:
            print(f"Error downloading from Kaggle: {e}")
            return False
    
    @staticmethod
    def download_from_google_drive(file_id: str, output_path: Path) -> bool:
        """Download dataset from Google Drive using gdown."""
        try:
            url = f"https://drive.google.com/uc?id={file_id}"
            print(f"Downloading from Google Drive: {file_id}")
            
            output_path.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(url, str(output_path), quiet=False)
            
            return True
        except Exception as e:
            print(f"Error downloading from Google Drive: {e}")
            return False


def download_cellpose_datasets():
    """Download Cellpose cyto2 and nuclei datasets."""
    print("\n" + "="*60)
    print("Downloading Cellpose Datasets")
    print("="*60)
    
    datasets_to_download = [
        ("cellpose_cyto2", "https://github.com/MouseLand/cellpose/releases/download/v1.0/cyto_train_set.zip"),
        ("cellpose_nuclei", "https://github.com/MouseLand/cellpose/releases/download/v1.0/nuclei_train_set.zip"),
    ]
    
    downloader = DatasetDownloader()
    
    for dataset_name, url in datasets_to_download:
        output_dir = DATA_ROOT / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nDataset: {dataset_name}")
        
        # Download from URL
        try:
            print(f"Downloading from: {url}")
            zip_path = output_dir / "data.zip"
            
            response = requests.get(url, stream=True)
            total_size = int(response.headers.get('content-length', 0))
            
            with open(zip_path, 'wb') as f:
                with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                        pbar.update(len(chunk))
            
            # Extract
            print(f"Extracting to {output_dir}")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(output_dir)
            
            zip_path.unlink()
            print(f"✓ {dataset_name} downloaded successfully")
        except Exception as e:
            print(f"✗ Error downloading {dataset_name}: {e}")


def download_kaggle_datasets():
    """Download datasets from Kaggle."""
    print("\n" + "="*60)
    print("Downloading Kaggle Datasets")
    print("="*60)
    
    if not KAGGLE_AVAILABLE:
        print("Kaggle API not available. Configure ~/.kaggle/kaggle.json and reinstall.")
        print("Install with: pip install kaggle")
        return
    
    kaggle_datasets = [
        ("conic", "massimoqe/conic"),
        ("panukey", "whats2coming/pannuke"),
        ("nuinsseg", "andrewmvd/nuinsseg"),
        ("bccd", "andrewmvd/bccd"),
        ("cryonuseg", "andrewmvd/cryonuseg"),
    ]
    
    downloader = DatasetDownloader()
    
    for dataset_name, kaggle_name in kaggle_datasets:
        output_dir = DATA_ROOT / dataset_name
        print(f"\n{dataset_name} ({kaggle_name})")
        
        if not downloader.download_from_kaggle(kaggle_name, output_dir):
            print(f"✗ Failed to download {dataset_name}")
        else:
            print(f"✓ {dataset_name} downloaded successfully")


def download_zenodo_datasets():
    """Download datasets from Zenodo."""
    print("\n" + "="*60)
    print("Downloading Zenodo Datasets")
    print("="*60)
    
    zenodo_datasets = [
        ("lynsec", "1234567"),  # Replace with actual Zenodo record ID
        ("monuseg", "1234567"),  # Replace with actual Zenodo record ID
    ]
    
    downloader = DatasetDownloader()
    
    for dataset_name, record_id in zenodo_datasets:
        output_dir = DATA_ROOT / dataset_name
        print(f"\n{dataset_name} (Zenodo record {record_id})")
        
        if not downloader.download_from_zenodo(record_id, output_dir):
            print(f"✗ Failed to download {dataset_name}")
        else:
            print(f"✓ {dataset_name} downloaded successfully")


def create_dummy_datasets():
    """Create dummy datasets for testing (small sample data)."""
    print("\n" + "="*60)
    print("Creating Dummy Datasets for Testing")
    print("="*60)
    
    from PIL import Image
    import numpy as np
    
    dummy_datasets = [
        "cellpose_cyto2",
        "cellpose_nuclei",
        "tissuenet",
        "livecell",
        "conic",
        "panukey",
    ]
    
    for dataset_name in dummy_datasets:
        output_dir = DATA_ROOT / dataset_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Creating dummy data for {dataset_name}...")
        
        # Create 5 dummy images and masks per dataset
        for i in range(5):
            # Create random image
            img_array = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img.save(output_dir / f"image_{i:03d}.png")
            
            # Create random mask
            mask_array = np.random.randint(0, 2, (512, 512), dtype=np.uint8)
            mask = Image.fromarray(mask_array * 255)
            mask.save(output_dir / f"image_{i:03d}_mask.png")
        
        print(f"✓ Dummy data created for {dataset_name}")


def main():
    """Main download script."""
    print("Cell & Nucleus Segmentation Dataset Downloader")
    print("="*60)
    
    # Create data directory
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    
    # Option: Download real datasets or use dummy data for testing
    if len(sys.argv) > 1 and sys.argv[1] == "--dummy":
        print("Using DUMMY datasets for testing...")
        create_dummy_datasets()
    else:
        print("\nDATA DOWNLOAD INSTRUCTIONS:")
        print("="*60)
        print("\n1. AUTOMATED DOWNLOADS (where available):")
        print("   - Cellpose: https://www.cellpose.org/dataset")
        print("   - Kaggle datasets require: pip install kaggle")
        print("     Then configure ~/.kaggle/kaggle.json\n")
        
        print("2. MANUAL DOWNLOADS NEEDED FOR:")
        print("   - TissueNet: https://datasets.deepcell.org/data")
        print("   - LiveCell: https://sartorius-research.github.io/livecell/")
        print("   - NeurIPS 2022: https://grand-challenge.org/")
        print("   - Other Zenodo/Google Drive links\n")
        
        print("3. Extract datasets into:")
        print(f"   {DATA_ROOT}\n")
        
        print("4. Create directory structure matching dataset names from config.py\n")
        
        print("Starting automated downloads...\n")
        
        download_cellpose_datasets()
        # download_kaggle_datasets()  # Requires Kaggle auth
        # download_zenodo_datasets()   # Need actual Zenodo IDs
        
        print("\n" + "="*60)
        print("Dataset Download Complete!")
        print("="*60)
        print(f"\nDatasets location: {DATA_ROOT}")
        print("Please manually download remaining datasets from instructions above.")


if __name__ == "__main__":
    main()
