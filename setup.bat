@echo off
REM Setup script for Windows

echo ==================================
echo Cell Segmentation Project Setup
echo ==================================

REM Check Python version
echo.
echo Checking Python version...
python --version

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo.
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo.
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Upgrade pip
echo.
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install dependencies
echo.
echo Installing dependencies...
pip install -r requirements.txt

REM Download dummy datasets
echo.
echo Setting up dummy datasets...
python data\download_datasets.py --dummy

REM Create necessary directories
echo.
echo Creating directories...
if not exist "weights" mkdir weights
if not exist "logs" mkdir logs
if not exist "data\datasets" mkdir data\datasets

echo.
echo ✓ Setup complete!
echo.
echo Next steps:
echo 1. Download datasets: python data\download_datasets.py
echo 2. Start training: python training\train.py
echo 3. Run inference: python inference\inference.py
echo 4. Start API: python -m uvicorn inference.api:create_app --reload
echo.
