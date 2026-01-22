#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Setup Environment Script

Verifikasi dan setup environment untuk training.
"""

import sys
import os
import subprocess
from pathlib import Path


def check_python_version():
    """Check Python version."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 10):
        print("⚠ Warning: Python 3.10+ recommended")
        return False
    
    print("✓ Python version OK")
    return True


def check_pytorch():
    """Check PyTorch installation."""
    try:
        import torch
        print(f"\nPyTorch version: {torch.__version__}")
        
        # Check CUDA
        if torch.cuda.is_available():
            print(f"✓ CUDA available: {torch.version.cuda}")
            print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
            
            props = torch.cuda.get_device_properties(0)
            print(f"  VRAM: {props.total_memory / 1024**3:.1f} GB")
            
            # Test GPU
            x = torch.randn(100, 100).cuda()
            y = x @ x.T
            print("✓ GPU computation test passed")
        else:
            print("⚠ CUDA not available - will use CPU")
        
        return True
    
    except ImportError:
        print("✗ PyTorch not installed")
        print("\nInstall with:")
        print("  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124")
        return False


def check_dependencies():
    """Check required dependencies."""
    dependencies = [
        ("cv2", "opencv-python"),
        ("PIL", "Pillow"),
        ("albumentations", "albumentations"),
        ("numpy", "numpy"),
        ("sklearn", "scikit-learn"),
        ("pandas", "pandas"),
        ("segmentation_models_pytorch", "segmentation-models-pytorch"),
        ("timm", "timm"),
        ("tqdm", "tqdm"),
        ("yaml", "PyYAML"),
        ("dotenv", "python-dotenv"),
        ("matplotlib", "matplotlib"),
    ]
    
    print("\nChecking dependencies:")
    missing = []
    
    for module, package in dependencies:
        try:
            __import__(module)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package}")
            missing.append(package)
    
    if missing:
        print(f"\nMissing packages: {', '.join(missing)}")
        print("Install with:")
        print(f"  pip install {' '.join(missing)}")
        return False
    
    print("\n✓ All dependencies installed")
    return True


def check_kaggle():
    """Check Kaggle API setup."""
    print("\nChecking Kaggle API:")
    
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if kaggle_json.exists():
        print(f"  ✓ kaggle.json found at {kaggle_json}")
        
        # Check permissions (Unix only)
        if os.name != 'nt':
            import stat
            mode = os.stat(kaggle_json).st_mode
            if mode & (stat.S_IRWXG | stat.S_IRWXO):
                print("  ⚠ Warning: kaggle.json has too open permissions")
                print("    Run: chmod 600 ~/.kaggle/kaggle.json")
        
        # Test API
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
            print("  ✓ Kaggle API authentication successful")
            return True
        except Exception as e:
            print(f"  ⚠ Kaggle API error: {e}")
            return False
    else:
        print(f"  ✗ kaggle.json not found")
        print("\n  Setup instructions:")
        print("  1. Go to https://www.kaggle.com/settings")
        print("  2. Click 'Create New Token'")
        print("  3. Save kaggle.json to ~/.kaggle/")
        return False


def create_directories():
    """Create project directories."""
    print("\nCreating directories:")
    
    directories = [
        "data/raw/segmentation",
        "data/raw/classification",
        "data/processed/segmentation/train/images",
        "data/processed/segmentation/train/masks",
        "data/processed/segmentation/val/images",
        "data/processed/segmentation/val/masks",
        "data/processed/classification/splits/train",
        "data/processed/classification/splits/val",
        "data/processed/classification/splits/test",
        "data/metadata",
        "checkpoints/segmentation",
        "checkpoints/classification",
        "logs/tensorboard/segmentation",
        "logs/tensorboard/classification",
        "logs/text",
        "outputs/predictions",
        "outputs/reports",
        "outputs/visualizations",
    ]
    
    for dir_path in directories:
        path = Path(dir_path)
        path.mkdir(parents=True, exist_ok=True)
        
        # Create .gitkeep for empty directories
        gitkeep = path / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()
    
    print(f"  ✓ Created {len(directories)} directories")


def create_env_file():
    """Create .env file if not exists."""
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if not env_file.exists():
        if env_example.exists():
            import shutil
            shutil.copy(env_example, env_file)
            print("\n✓ Created .env from .env.example")
            print("  Please edit .env with your settings")
        else:
            # Create basic .env
            env_content = """# Water Quality System Configuration
DEVICE=auto
SEG_BATCH_SIZE=4
CLS_BATCH_SIZE=16
NUM_WORKERS=2
USE_AMP=true
RANDOM_SEED=42
"""
            env_file.write_text(env_content)
            print("\n✓ Created .env file")
    else:
        print("\n✓ .env file exists")


def print_summary():
    """Print setup summary."""
    print("\n" + "=" * 60)
    print("SETUP SUMMARY")
    print("=" * 60)
    
    # GPU info
    try:
        import torch
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            props = torch.cuda.get_device_properties(0)
            print(f"VRAM: {props.total_memory / 1024**3:.1f} GB")
            
            # Recommended batch sizes
            vram_gb = props.total_memory / 1024**3
            if vram_gb >= 8:
                seg_bs, cls_bs = 8, 32
            elif vram_gb >= 6:
                seg_bs, cls_bs = 4, 16
            elif vram_gb >= 4:
                seg_bs, cls_bs = 2, 8
            else:
                seg_bs, cls_bs = 1, 4
            
            print(f"\nRecommended batch sizes for {vram_gb:.1f}GB VRAM:")
            print(f"  Segmentation: {seg_bs}")
            print(f"  Classification: {cls_bs}")
        else:
            print("GPU: Not available (CPU mode)")
    except:
        pass
    
    print("\n" + "=" * 60)
    print("NEXT STEPS")
    print("=" * 60)
    print("1. Download datasets:")
    print("   python scripts/01_download_data.py --all")
    print("\n2. Preprocess data:")
    print("   python scripts/02_preprocess_segmentation.py")
    print("   python scripts/03_preprocess_classification.py")
    print("\n3. Train models:")
    print("   python scripts/04_train_segmentation.py")
    print("   python scripts/07_train_classification.py")
    print("=" * 60)


def main():
    """Main function."""
    print("=" * 60)
    print("WATER QUALITY SYSTEM - ENVIRONMENT SETUP")
    print("=" * 60)
    
    checks = [
        ("Python version", check_python_version),
        ("PyTorch", check_pytorch),
        ("Dependencies", check_dependencies),
        ("Kaggle API", check_kaggle),
    ]
    
    results = {}
    for name, check_func in checks:
        results[name] = check_func()
    
    # Create directories and files
    create_directories()
    create_env_file()
    
    # Print summary
    print_summary()
    
    # Final status
    all_passed = all(results.values())
    
    if all_passed:
        print("\n✓ Environment setup complete!")
    else:
        print("\n⚠ Some checks failed. Please fix issues above.")
        failed = [name for name, passed in results.items() if not passed]
        print(f"  Failed: {', '.join(failed)}")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())