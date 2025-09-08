#!/bin/bash

# PokeScan Environment Setup Script
echo "Setting up PokeScan environment..."

# Check if running on macOS
if [[ "$OSTYPE" == "darwin"* ]]; then
    echo "Detected macOS"
else
    echo "This script is optimized for macOS, but will continue..."
fi

# Create virtual environment
echo "Creating Python virtual environment..."
python3 -m venv pokescan_env
source pokescan_env/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA 12.8 support (will fall back to CPU on macOS)
echo "Installing PyTorch with CUDA 12.8 support..."
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# Install other requirements
echo "Installing other requirements..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating project directories..."
mkdir -p data/raw data/yolo models/mobilenet models/yolo results visualizations logs notebooks

# Setup Kaggle API (if not already configured)
echo "Checking Kaggle API configuration..."
if [ ! -f ~/.kaggle/kaggle.json ]; then
    echo "Kaggle API not configured. Please:"
    echo "1. Go to https://www.kaggle.com/account"
    echo "2. Create API token and download kaggle.json"
    echo "3. Place it in ~/.kaggle/kaggle.json"
    echo "4. Run: chmod 600 ~/.kaggle/kaggle.json"
else
    echo "Kaggle API already configured."
fi

# Test installations
echo "Testing installations..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torchvision; print(f'TorchVision version: {torchvision.__version__}')"

echo "Environment setup complete!"
echo ""
echo "To activate the environment, run:"
echo "source pokescan_env/bin/activate"
echo ""
echo "To start training, run:"
echo "python src/train.py --mode all --download"
