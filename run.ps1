<# 
.SYNOPSIS
    Water Quality System - PowerShell Build Script (Windows)

.DESCRIPTION
    Alternatif Makefile untuk Windows PowerShell.
    
.EXAMPLE
    .\run.ps1 help
    .\run.ps1 install
    .\run.ps1 app
    .\run.ps1 train
#>

param(
    [Parameter(Position=0)]
    [string]$Command = "help"
)

# Colors
function Write-ColorOutput($ForegroundColor) {
    $fc = $host.UI.RawUI.ForegroundColor
    $host.UI.RawUI.ForegroundColor = $ForegroundColor
    if ($args) {
        Write-Output $args
    }
    $host.UI.RawUI.ForegroundColor = $fc
}

function Show-Banner {
    Write-Host ""
    Write-Host "============================================" -ForegroundColor Cyan
    Write-Host "   Water Quality Analysis System" -ForegroundColor Cyan
    Write-Host "============================================" -ForegroundColor Cyan
    Write-Host ""
}

function Show-Help {
    Show-Banner
    Write-Host "Available Commands:" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  Setup:" -ForegroundColor Green
    Write-Host "    install       - Install all dependencies"
    Write-Host "    install-fix   - Fix scipy/albumentations issues"
    Write-Host "    setup         - Run environment setup script"
    Write-Host ""
    Write-Host "  Data:" -ForegroundColor Green
    Write-Host "    download      - Download datasets from Kaggle"
    Write-Host "    preprocess    - Preprocess all data"
    Write-Host ""
    Write-Host "  Training:" -ForegroundColor Green
    Write-Host "    train         - Train all models"
    Write-Host "    train-seg     - Train segmentation model only"
    Write-Host "    train-cls     - Train classification model only"
    Write-Host "    generate-mask - Generate masked dataset"
    Write-Host ""
    Write-Host "  Evaluation:" -ForegroundColor Green
    Write-Host "    evaluate      - Evaluate all models"
    Write-Host "    eval-seg      - Evaluate segmentation only"
    Write-Host "    eval-cls      - Evaluate classification only"
    Write-Host ""
    Write-Host "  Application:" -ForegroundColor Green
    Write-Host "    app           - Run Streamlit web app"
    Write-Host "    inference     - Run inference on images"
    Write-Host ""
    Write-Host "  Testing:" -ForegroundColor Green
    Write-Host "    test          - Run all tests"
    Write-Host "    test-fast     - Run fast tests only"
    Write-Host ""
    Write-Host "  Utilities:" -ForegroundColor Green
    Write-Host "    clean         - Clean temporary files"
    Write-Host "    check         - Check GPU and environment"
    Write-Host ""
    Write-Host "Usage: .\run.ps1 <command>" -ForegroundColor White
    Write-Host ""
}

function Install-Dependencies {
    Show-Banner
    Write-Host "Installing dependencies..." -ForegroundColor Yellow
    
    # Upgrade pip
    Write-Host "`n[1/4] Upgrading pip..." -ForegroundColor Cyan
    python -m pip install --upgrade pip
    
    # Install PyTorch with CUDA
    Write-Host "`n[2/4] Installing PyTorch..." -ForegroundColor Cyan
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    
    # Install main requirements
    Write-Host "`n[3/4] Installing main requirements..." -ForegroundColor Cyan
    pip install -r requirements.txt
    
    # Install app requirements
    Write-Host "`n[4/4] Installing app requirements..." -ForegroundColor Cyan
    pip install -r requirements-app.txt
    
    Write-Host "`n✓ Installation complete!" -ForegroundColor Green
}

function Install-Fix {
    Show-Banner
    Write-Host "Fixing scipy/albumentations issues..." -ForegroundColor Yellow
    
    # Uninstall corrupted packages
    Write-Host "`n[1/3] Uninstalling corrupted packages..." -ForegroundColor Cyan
    pip uninstall scipy albumentations albucore -y
    
    # Clear pip cache
    Write-Host "`n[2/3] Clearing pip cache..." -ForegroundColor Cyan
    pip cache purge
    
    # Reinstall
    Write-Host "`n[3/3] Reinstalling packages..." -ForegroundColor Cyan
    pip install scipy --no-cache-dir
    pip install albumentations --no-cache-dir
    
    Write-Host "`n✓ Fix complete! Try running your command again." -ForegroundColor Green
}

function Run-Setup {
    Show-Banner
    Write-Host "Running environment setup..." -ForegroundColor Yellow
    python scripts/00_setup_environment.py
}

function Download-Data {
    Show-Banner
    Write-Host "Downloading datasets..." -ForegroundColor Yellow
    python scripts/01_download_data.py --all
}

function Run-Preprocess {
    Show-Banner
    Write-Host "Preprocessing data..." -ForegroundColor Yellow
    
    Write-Host "`n[1/2] Preprocessing segmentation data..." -ForegroundColor Cyan
    python scripts/02_preprocess_segmentation.py
    
    Write-Host "`n[2/2] Preprocessing classification data..." -ForegroundColor Cyan
    python scripts/03_preprocess_classification.py
    
    Write-Host "`n✓ Preprocessing complete!" -ForegroundColor Green
}

function Train-All {
    Show-Banner
    Write-Host "Training all models..." -ForegroundColor Yellow
    
    Train-Segmentation
    Generate-MaskedDataset
    Train-Classification
    
    Write-Host "`n✓ All training complete!" -ForegroundColor Green
}

function Train-Segmentation {
    Write-Host "`nTraining segmentation model..." -ForegroundColor Cyan
    python scripts/04_train_segmentation.py
}

function Train-Classification {
    Write-Host "`nTraining classification model..." -ForegroundColor Cyan
    python scripts/07_train_classification.py
}

function Generate-MaskedDataset {
    Write-Host "`nGenerating masked dataset..." -ForegroundColor Cyan
    python scripts/06_generate_masked_dataset.py
}

function Run-Evaluate {
    Show-Banner
    Write-Host "Evaluating models..." -ForegroundColor Yellow
    
    Write-Host "`n[1/2] Evaluating segmentation..." -ForegroundColor Cyan
    python scripts/05_evaluate_segmentation.py
    
    Write-Host "`n[2/2] Evaluating classification..." -ForegroundColor Cyan
    python scripts/08_evaluate_classification.py
    
    Write-Host "`n✓ Evaluation complete!" -ForegroundColor Green
}

function Evaluate-Segmentation {
    Write-Host "`nEvaluating segmentation model..." -ForegroundColor Cyan
    python scripts/05_evaluate_segmentation.py
}

function Evaluate-Classification {
    Write-Host "`nEvaluating classification model..." -ForegroundColor Cyan
    python scripts/08_evaluate_classification.py
}

function Run-App {
    Show-Banner
    Write-Host "Starting Streamlit app..." -ForegroundColor Yellow
    Write-Host "Access at: http://localhost:8501" -ForegroundColor Cyan
    Write-Host ""
    streamlit run app/main.py
}

function Run-Inference {
    param([string]$InputPath = "")
    
    Show-Banner
    if ($InputPath -eq "") {
        Write-Host "Usage: .\run.ps1 inference <input_path>" -ForegroundColor Yellow
        Write-Host "Example: .\run.ps1 inference data/test_images" -ForegroundColor White
        return
    }
    
    Write-Host "Running inference on: $InputPath" -ForegroundColor Yellow
    python scripts/09_run_inference.py $InputPath
}

function Run-Tests {
    Show-Banner
    Write-Host "Running all tests..." -ForegroundColor Yellow
    pytest tests/ -v
}

function Run-FastTests {
    Show-Banner
    Write-Host "Running fast tests..." -ForegroundColor Yellow
    pytest tests/ -v -m "not slow"
}

function Clean-Project {
    Show-Banner
    Write-Host "Cleaning temporary files..." -ForegroundColor Yellow
    
    # Remove Python cache
    Get-ChildItem -Path . -Include "__pycache__" -Recurse -Directory | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    Get-ChildItem -Path . -Include "*.pyc" -Recurse | Remove-Item -Force -ErrorAction SilentlyContinue
    Get-ChildItem -Path . -Include ".pytest_cache" -Recurse -Directory | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
    
    Write-Host "✓ Cleanup complete!" -ForegroundColor Green
}

function Check-Environment {
    Show-Banner
    Write-Host "Checking environment..." -ForegroundColor Yellow
    
    # Python version
    Write-Host "`nPython:" -ForegroundColor Cyan
    python --version
    
    # PyTorch and CUDA
    Write-Host "`nPyTorch & CUDA:" -ForegroundColor Cyan
    python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
    
    # Key packages
    Write-Host "`nKey Packages:" -ForegroundColor Cyan
    python -c "import segmentation_models_pytorch as smp; print(f'SMP: {smp.__version__}')" 2>$null
    python -c "import albumentations as A; print(f'Albumentations: {A.__version__}')" 2>$null
    python -c "import streamlit as st; print(f'Streamlit: {st.__version__}')" 2>$null
    
    # Model checkpoints
    Write-Host "`nModel Checkpoints:" -ForegroundColor Cyan
    if (Test-Path "checkpoints/segmentation/best_model.pth") {
        Write-Host "  ✓ Segmentation model found" -ForegroundColor Green
    } else {
        Write-Host "  ✗ Segmentation model NOT found" -ForegroundColor Red
    }
    
    if (Test-Path "checkpoints/classification/best_model.pth") {
        Write-Host "  ✓ Classification model found" -ForegroundColor Green
    } else {
        Write-Host "  ✗ Classification model NOT found" -ForegroundColor Red
    }
    
    Write-Host ""
}

# Main switch
switch ($Command.ToLower()) {
    "help"          { Show-Help }
    "install"       { Install-Dependencies }
    "install-fix"   { Install-Fix }
    "setup"         { Run-Setup }
    "download"      { Download-Data }
    "preprocess"    { Run-Preprocess }
    "train"         { Train-All }
    "train-seg"     { Train-Segmentation }
    "train-cls"     { Train-Classification }
    "generate-mask" { Generate-MaskedDataset }
    "evaluate"      { Run-Evaluate }
    "eval-seg"      { Evaluate-Segmentation }
    "eval-cls"      { Evaluate-Classification }
    "app"           { Run-App }
    "inference"     { Run-Inference $args[0] }
    "test"          { Run-Tests }
    "test-fast"     { Run-FastTests }
    "clean"         { Clean-Project }
    "check"         { Check-Environment }
    default         { 
        Write-Host "Unknown command: $Command" -ForegroundColor Red
        Write-Host "Use '.\run.ps1 help' for available commands" -ForegroundColor Yellow
    }
}