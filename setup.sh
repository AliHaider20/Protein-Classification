#!/bin/bash
# Setup script for the project

set -e

echo "=================================="
echo "Cell Segmentation Project Setup"
echo "=================================="

# Check Python version
echo ""
echo "Checking Python version..."
python --version

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo ""
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

# Download dummy datasets
echo ""
echo "Setting up dummy datasets..."
python data/download_datasets.py --dummy

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p weights logs data/datasets

echo ""
echo "✓ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Download datasets: python data/download_datasets.py"
echo "2. Start training: python training/train.py"
echo "3. Run inference: python inference/inference.py"
echo "4. Start API: python -m uvicorn inference.api:create_app --reload"
echo ""
