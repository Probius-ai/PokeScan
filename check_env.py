"""
PokeScan: Pokemon Object Detection and Classification
===================================================

Environment setup validation and quick start guide.
"""

import torch
import torchvision
import sys
from pathlib import Path

def check_environment():
    """Check if the environment is properly set up"""
    
    print("PokeScan Environment Check")
    print("=" * 50)
    
    # Python version
    print(f"Python: {sys.version}")
    
    # PyTorch
    print(f"PyTorch: {torch.__version__}")
    print(f"TorchVision: {torchvision.__version__}")
    
    # CUDA
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # Check required libraries
    required_libs = [
        'numpy', 'pandas', 'matplotlib', 'seaborn', 
        'cv2', 'PIL', 'sklearn', 'yaml', 'tqdm'
    ]
    
    missing_libs = []
    for lib in required_libs:
        try:
            __import__(lib)
            print(f"✓ {lib}")
        except ImportError:
            print(f"✗ {lib} (missing)")
            missing_libs.append(lib)
    
    # Check optional libraries
    optional_libs = ['ultralytics', 'timm', 'kaggle', 'albumentations', 'wandb']
    
    for lib in optional_libs:
        try:
            __import__(lib)
            print(f"✓ {lib}")
        except ImportError:
            print(f"⚠ {lib} (optional, install if needed)")
    
    # Check project structure
    required_dirs = ['data', 'models', 'configs', 'src', 'utils']
    for dir_name in required_dirs:
        if Path(dir_name).exists():
            print(f"✓ {dir_name}/")
        else:
            print(f"✗ {dir_name}/ (missing)")
    
    if missing_libs:
        print(f"\nMissing libraries: {', '.join(missing_libs)}")
        print("Run: pip install -r requirements.txt")
    else:
        print("\n🎉 Environment setup complete!")
        
    return len(missing_libs) == 0

def quick_start_guide():
    """Print quick start guide"""
    
    print("\nQuick Start Guide")
    print("=" * 50)
    
    print("1. Setup Environment:")
    print("   chmod +x setup.sh && ./setup.sh")
    
    print("\n2. Download Dataset:")
    print("   python src/train.py --mode data --download")
    
    print("\n3. Train YOLO (Object Detection):")
    print("   python src/train.py --mode detection")
    
    print("\n4. Train MobileNet (Classification):")
    print("   python src/train.py --mode classification")
    
    print("\n5. Train Both Models:")
    print("   python src/train.py --mode all --download")
    
    print("\n6. Evaluate Models:")
    print("   python src/train.py --mode evaluate")
    
    print("\nFor detailed setup, see notebooks/pokescan_setup.ipynb")

if __name__ == "__main__":
    env_ok = check_environment()
    
    if env_ok:
        quick_start_guide()
    else:
        print("\nPlease fix the environment issues first.")
