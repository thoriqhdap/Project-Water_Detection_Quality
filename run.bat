@echo off
REM ============================================================================
REM Water Quality System - Windows Batch Script
REM ============================================================================
REM Usage: run.bat <command>
REM Example: run.bat app
REM ============================================================================

setlocal enabledelayedexpansion

if "%1"=="" goto :help
if "%1"=="help" goto :help
if "%1"=="install" goto :install
if "%1"=="install-fix" goto :install_fix
if "%1"=="setup" goto :setup
if "%1"=="download" goto :download
if "%1"=="preprocess" goto :preprocess
if "%1"=="train" goto :train
if "%1"=="train-seg" goto :train_seg
if "%1"=="train-cls" goto :train_cls
if "%1"=="generate-mask" goto :generate_mask
if "%1"=="evaluate" goto :evaluate
if "%1"=="app" goto :app
if "%1"=="inference" goto :inference
if "%1"=="test" goto :test
if "%1"=="clean" goto :clean
if "%1"=="check" goto :check

echo Unknown command: %1
echo Use 'run.bat help' for available commands
goto :eof

:help
echo.
echo ============================================
echo    Water Quality Analysis System
echo ============================================
echo.
echo Available Commands:
echo.
echo   Setup:
echo     install       - Install all dependencies
echo     install-fix   - Fix scipy/albumentations issues
echo     setup         - Run environment setup script
echo.
echo   Data:
echo     download      - Download datasets
echo     preprocess    - Preprocess all data
echo.
echo   Training:
echo     train         - Train all models
echo     train-seg     - Train segmentation only
echo     train-cls     - Train classification only
echo     generate-mask - Generate masked dataset
echo.
echo   Evaluation:
echo     evaluate      - Evaluate all models
echo.
echo   Application:
echo     app           - Run Streamlit web app
echo     inference     - Run inference
echo.
echo   Testing:
echo     test          - Run all tests
echo.
echo   Utilities:
echo     clean         - Clean temporary files
echo     check         - Check environment
echo.
echo Usage: run.bat ^<command^>
echo.
goto :eof

:install
echo.
echo Installing dependencies...
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -r requirements-app.txt
echo.
echo Done!
goto :eof

:install_fix
echo.
echo Fixing scipy/albumentations issues...
pip uninstall scipy albumentations albucore -y
pip cache purge
pip install scipy --no-cache-dir
pip install albumentations --no-cache-dir
echo.
echo Done! Try running your command again.
goto :eof

:setup
echo.
echo Running environment setup...
python scripts/00_setup_environment.py
goto :eof

:download
echo.
echo Downloading datasets...
python scripts/01_download_data.py --all
goto :eof

:preprocess
echo.
echo Preprocessing data...
python scripts/02_preprocess_segmentation.py
python scripts/03_preprocess_classification.py
echo Done!
goto :eof

:train
echo.
echo Training all models...
python scripts/04_train_segmentation.py
python scripts/06_generate_masked_dataset.py
python scripts/07_train_classification.py
echo Done!
goto :eof

:train_seg
echo.
echo Training segmentation model...
python scripts/04_train_segmentation.py
goto :eof

:train_cls
echo.
echo Training classification model...
python scripts/07_train_classification.py
goto :eof

:generate_mask
echo.
echo Generating masked dataset...
python scripts/06_generate_masked_dataset.py
goto :eof

:evaluate
echo.
echo Evaluating models...
python scripts/05_evaluate_segmentation.py
python scripts/08_evaluate_classification.py
echo Done!
goto :eof

:app
echo.
echo Starting Streamlit app...
echo Access at: http://localhost:8501
streamlit run app/main.py
goto :eof

:inference
echo.
echo Running inference...
if "%2"=="" (
    echo Usage: run.bat inference ^<input_path^>
    goto :eof
)
python scripts/09_run_inference.py %2
goto :eof

:test
echo.
echo Running tests...
pytest tests/ -v
goto :eof

:clean
echo.
echo Cleaning temporary files...
for /d /r %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"
for /r %%f in (*.pyc) do @if exist "%%f" del "%%f"
echo Done!
goto :eof

:check
echo.
echo Checking environment...
echo.
echo Python:
python --version
echo.
echo PyTorch:
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
echo.
echo Model Checkpoints:
if exist "checkpoints\segmentation\best_model.pth" (
    echo   [OK] Segmentation model found
) else (
    echo   [X] Segmentation model NOT found
)
if exist "checkpoints\classification\best_model.pth" (
    echo   [OK] Classification model found
) else (
    echo   [X] Classification model NOT found
)
echo.
goto :eof