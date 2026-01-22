# 🌊 Water Quality Analyzer

**Sistem Computer Vision untuk Identifikasi Kualitas Air**

Aplikasi berbasis AI yang menggunakan deep learning untuk menganalisis kualitas air dari gambar. Sistem ini menggunakan pendekatan dua tahap: **Water Segmentation** untuk mendeteksi area air, dan **Water Quality Classification** untuk mengklasifikasikan kualitas air.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📋 Daftar Isi

- [Fitur](#-fitur)
- [Arsitektur Sistem](#-arsitektur-sistem)
- [Struktur Project](#-struktur-project)
- [Persyaratan Sistem](#-persyaratan-sistem)
- [Instalasi](#-instalasi)
- [Panduan GitHub](#-panduan-github)
- [Training Model](#-training-model)
- [Menjalankan Aplikasi](#-menjalankan-aplikasi)
- [Troubleshooting](#-troubleshooting)
- [Kontributor](#-kontributor)

---

## ✨ Fitur

- **Water Segmentation**: Mendeteksi dan memisahkan area air dari gambar menggunakan U-Net dengan encoder ResNet34
- **Water Quality Classification**: Mengklasifikasikan kualitas air menjadi 4 kategori:
  - 🟢 **Bersih** (Clean)
  - 🟡 **Sedikit Kotor** (Slightly Polluted)
  - 🟠 **Kotor** (Polluted)
  - 🔴 **Sangat Tercemar** (Heavily Polluted)
- **Web Interface**: Aplikasi Streamlit yang user-friendly
- **GPU Support**: Mendukung training dan inference dengan NVIDIA GPU
- **Visualisasi**: Menampilkan mask overlay, masked image, dan probability distribution

---

## 🏗 Arsitektur Sistem

```
┌─────────────────────────────────────────────────────────────────┐
│                         INPUT IMAGE                              │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    TAHAP 1: SEGMENTATION                         │
│                                                                  │
│    Model: U-Net + ResNet34 Encoder                              │
│    Output: Binary Mask (Water vs Non-Water)                     │
│    Metrics: IoU ~78%, Dice ~88%                                 │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   TAHAP 2: CLASSIFICATION                        │
│                                                                  │
│    Model: EfficientNet-B2                                       │
│    Input: Masked Water Region                                   │
│    Output: 4 Classes (Bersih/Sedikit Kotor/Kotor/Tercemar)     │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                         OUTPUT                                   │
│                                                                  │
│    • Water Detection Status                                     │
│    • Quality Classification + Confidence                        │
│    • Visualization (Mask Overlay, Segmentation)                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Struktur Project

```
water_quality_project/
│
├── 📁 app/                          # Streamlit Application
│   ├── main.py                      # Entry point aplikasi
│   ├── config.py                    # Konfigurasi app
│   ├── components/                  # UI Components
│   │   ├── sidebar.py
│   │   ├── results.py
│   │   └── visualizations.py
│   └── utils/                       # Utilities
│       ├── model_loader.py          # Load models
│       └── predictor.py             # Prediction pipeline
│
├── 📁 src/                          # Source Code
│   ├── data/                        # Dataset & Transforms
│   ├── models/                      # Model Architectures
│   │   ├── segmentation.py          # U-Net, DeepLabV3+
│   │   └── classification.py        # EfficientNet, ResNet
│   ├── training/                    # Training Logic
│   │   ├── segmentation_trainer.py
│   │   └── classification_trainer.py
│   ├── inference/                   # Inference Pipeline
│   └── utils/                       # Utilities
│
├── 📁 scripts/                      # Training Scripts
│   ├── 00_setup_environment.py
│   ├── 01_download_data.py
│   ├── 02_preprocess_segmentation.py
│   ├── 03_preprocess_classification.py
│   ├── 04_train_segmentation.py
│   ├── 05_evaluate_segmentation.py
│   ├── 06_generate_masked_dataset.py
│   ├── 07_train_classification.py
│   ├── 08_evaluate_classification.py
│   └── 09_run_inference.py
│
├── 📁 configs/                      # Configuration Files
│   ├── training/
│   │   ├── segmentation.yaml
│   │   └── classification.yaml
│   └── app/
│       └── config.yaml
│
├── 📁 data/                         # Datasets
│   ├── raw/                         # Raw downloaded data
│   └── processed/                   # Preprocessed data
│
├── 📁 checkpoints/                  # Trained Models
│   ├── segmentation/
│   │   └── best_model.pth
│   └── classification/
│       └── best_model.pth
│
├── 📁 notebooks/                    # Jupyter Notebooks
├── 📁 tests/                        # Unit Tests
├── 📁 docker/                       # Docker Files
│
├── requirements.txt                 # All dependencies
├── requirements-app.txt             # App-only dependencies
├── requirements-training.txt        # Training dependencies
├── run.ps1                          # Windows PowerShell script
├── run.bat                          # Windows Batch script
└── README.md                        # Dokumentasi ini
```

---

## 💻 Persyaratan Sistem

### Minimum Requirements
- **OS**: Windows 10/11, Linux, macOS
- **Python**: 3.10 atau lebih baru
- **RAM**: 8 GB
- **Storage**: 10 GB free space

### Recommended (untuk Training)
- **GPU**: NVIDIA GPU dengan CUDA support (RTX 3060 atau lebih baik)
- **VRAM**: 6 GB atau lebih
- **RAM**: 16 GB
- **Storage**: 20 GB free space

---

## 🚀 Instalasi

### 1. Clone Repository

```bash
git clone https://github.com/USERNAME/water_quality_project.git
cd water_quality_project
```

### 2. Buat Virtual Environment (Opsional tapi Direkomendasikan)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
# Untuk menjalankan aplikasi saja
pip install -r requirements-app.txt

# Untuk training model
pip install -r requirements-training.txt

# Semua dependencies
pip install -r requirements.txt
```

### 4. Install PyTorch dengan CUDA (Jika ada GPU)

```bash
# Cek versi CUDA Anda dulu
nvidia-smi

# Install PyTorch sesuai CUDA version
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 📤 Panduan GitHub

### Untuk Project Owner (Upload Pertama Kali)

#### 1. Buat Repository di GitHub
1. Buka https://github.com/new
2. Isi nama repository: `water_quality_project`
3. Pilih **Private** atau **Public**
4. **JANGAN** centang "Add README" (kita sudah punya)
5. Klik **Create repository**

#### 2. Setup Git di Local

```bash
# Masuk ke folder project
cd "F:\WIP - PROJEK KODING\water_quality_project"

# Inisialisasi Git
git init

# Tambahkan semua file
git add .

# Commit pertama
git commit -m "Initial commit: Water Quality Analyzer"

# Hubungkan ke GitHub (ganti USERNAME dengan username GitHub Anda)
git remote add origin https://github.com/USERNAME/water_quality_project.git

# Push ke GitHub
git branch -M main
git push -u origin main
```

#### 3. Upload File Besar (Model Checkpoints)

Karena file model (`.pth`) berukuran besar (>100MB), gunakan **Git LFS**:

```bash
# Install Git LFS
git lfs install

# Track file .pth
git lfs track "*.pth"

# Commit .gitattributes
git add .gitattributes
git commit -m "Add Git LFS tracking for model files"

# Push
git push
```

**Alternatif**: Upload model ke Google Drive dan share linknya di README.

---

### Untuk Anggota Tim (Clone/Pull)

#### 1. Clone Repository

```bash
# Clone project
git clone https://github.com/USERNAME/water_quality_project.git

# Masuk ke folder
cd water_quality_project
```

#### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

#### 3. Download Model Checkpoints

Jika model tidak ada di Git (karena terlalu besar):

**Opsi A**: Download dari Google Drive
```
Link: [MASUKKAN_LINK_GOOGLE_DRIVE]
Extract ke folder: checkpoints/
```

**Opsi B**: Training ulang (lihat bagian Training Model)

#### 4. Pull Update Terbaru

```bash
# Ambil perubahan terbaru dari GitHub
git pull origin main
```

#### 5. Push Perubahan Anda

```bash
# Cek status file yang berubah
git status

# Tambahkan file yang diubah
git add .

# Atau tambahkan file spesifik
git add nama_file.py

# Commit dengan pesan
git commit -m "Deskripsi perubahan yang dilakukan"

# Push ke GitHub
git push origin main
```

---

### Tips Kolaborasi Git

#### Hindari Konflik
```bash
# Selalu pull sebelum mulai kerja
git pull origin main

# Setelah selesai, push segera
git push origin main
```

#### Buat Branch untuk Fitur Baru
```bash
# Buat branch baru
git checkout -b fitur-baru

# Kerja di branch tersebut...

# Setelah selesai, merge ke main
git checkout main
git merge fitur-baru
git push origin main
```

#### File yang Tidak Perlu di-Upload
File `.gitignore` sudah mengatur file yang diabaikan:
- `__pycache__/` - Cache Python
- `*.pyc` - Compiled Python
- `venv/` - Virtual environment
- `data/raw/` - Dataset mentah (terlalu besar)
- `.env` - Environment variables

---

## 🎓 Training Model

### Alur Training Lengkap

```
┌──────────────────────────────────────────────────────────────────┐
│  STEP 1: Download Dataset                                        │
│  python scripts/01_download_data.py --segmentation water_bodies  │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  STEP 2: Preprocess Segmentation Data                            │
│  python scripts/02_preprocess_segmentation.py                    │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  STEP 3: Train Segmentation Model                                │
│  python scripts/04_train_segmentation.py                         │
│  ⏱️ Waktu: ~2 jam (GPU RTX 3060)                                 │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  STEP 4: Preprocess Classification Data                          │
│  python scripts/03_preprocess_classification.py                  │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  STEP 5: Train Classification Model                              │
│  python scripts/07_train_classification.py                       │
│  ⏱️ Waktu: ~7 jam (GPU RTX 3060)                                 │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│  STEP 6: Jalankan Aplikasi                                       │
│  streamlit run app/main.py                                       │
└──────────────────────────────────────────────────────────────────┘
```

---

### Step-by-Step Training

#### Step 1: Setup Environment

```powershell
# Cek GPU tersedia
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
```

#### Step 2: Download Dataset Segmentasi

```powershell
# Menggunakan Kaggle CLI
kaggle datasets download -d franciscoescobar/satellite-images-of-water-bodies -p data/raw/segmentation/water_bodies --unzip
```

#### Step 3: Preprocess Segmentation Data

```powershell
python scripts/02_preprocess_segmentation.py
```

**Output yang diharapkan:**
```
Processing train: 1988
Processing val: 426
Processing test: 427
Done!
```

#### Step 4: Training Segmentation Model

```powershell
python scripts/04_train_segmentation.py
```

**Output yang diharapkan:**
```
============================================================
SEGMENTATION MODEL TRAINING
============================================================
Device: cuda
GPU: NVIDIA GeForce RTX 3060 Laptop GPU

Epoch 1/50
  Train: iou: 0.5547 | dice: 0.7136 | loss: 0.4122
  Val:   iou: 0.6579 | dice: 0.7936 | loss: 0.3213
  ✓ Saved best model: val_iou=0.6579

...

✓ Training complete!
  Best IoU: ~0.78
```

#### Step 5: Buat Dataset Classification

```powershell
# Buat folder dan copy gambar
python -c "
import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm

SOURCE_DIR = Path('data/raw/segmentation/water_bodies/Water Bodies Dataset/Images')
TARGET_DIR = Path('data/raw/classification/water_quality_images')
CLASSES = ['bersih', 'sedikit_kotor', 'kotor', 'sangat_tercemar']

for cls in CLASSES:
    (TARGET_DIR / cls).mkdir(parents=True, exist_ok=True)

images = list(SOURCE_DIR.glob('*.jpg')) + list(SOURCE_DIR.glob('*.png'))
print(f'Found {len(images)} images')

random.seed(42)
random.shuffle(images)
per_class = len(images) // 4

for i, cls in enumerate(CLASSES):
    start = i * per_class
    end = start + per_class if i < 3 else len(images)
    class_images = images[start:end]
    print(f'Copying {len(class_images)} images to {cls}/')
    for img in tqdm(class_images, desc=cls):
        shutil.copy(img, TARGET_DIR / cls / img.name)
print('Done!')
"
```

#### Step 6: Preprocess Classification Data

```powershell
python scripts/03_preprocess_classification.py
```

#### Step 7: Training Classification Model

```powershell
python scripts/07_train_classification.py
```

**Catatan:** Training classification membutuhkan waktu lebih lama (~7 jam dengan RTX 3060).

---

### Menggunakan run.ps1 (Windows)

```powershell
# Lihat semua perintah
.\run.ps1 help

# Install dependencies
.\run.ps1 install

# Cek environment
.\run.ps1 check

# Training segmentation
.\run.ps1 train-seg

# Training classification
.\run.ps1 train-cls

# Jalankan app
.\run.ps1 app
```

---

## 🖥️ Menjalankan Aplikasi

### Cara Cepat

```powershell
streamlit run app/main.py
```

Buka browser dan akses: **http://localhost:8501**

### Menggunakan run.ps1

```powershell
.\run.ps1 app
```

### Penggunaan Aplikasi

1. **Upload Gambar**: Klik "Browse files" atau drag-and-drop gambar
2. **Tunggu Analisis**: Sistem akan otomatis:
   - Mendeteksi area air (Segmentation)
   - Mengklasifikasikan kualitas air
3. **Lihat Hasil**:
   - ✅ Water Detected (persentase)
   - 🏷️ Classification Result (kelas + confidence)
   - 📊 Probability Distribution
   - 🖼️ Visualizations (Mask Overlay, Masked Image)

### Settings yang Bisa Diatur

| Setting | Default | Fungsi |
|---------|---------|--------|
| Segmentation Threshold | 0.50 | Sensitivitas deteksi air |
| Min Water Ratio | 0.18 | Minimal persentase air untuk klasifikasi |
| Show Visualizations | ✅ | Tampilkan gambar hasil |

---

## 🔧 Troubleshooting

### Error: CUDA out of memory

```powershell
# Kurangi batch size di config
# Edit: configs/training/segmentation.yaml
batch_size: 2  # Kurangi dari 4
```

### Error: torch.load() weights_only

```python
# Tambahkan weights_only=False
checkpoint = torch.load(path, map_location=device, weights_only=False)
```

### Error: Module not found

```powershell
# Install ulang dependencies
pip install -r requirements.txt --force-reinstall
```

### Error: Input type mismatch (CPU vs GPU)

Pastikan model dan input ada di device yang sama:
```python
model = model.to(device)
input_tensor = input_tensor.to(device)
```

### Streamlit: Port already in use

```powershell
# Gunakan port lain
streamlit run app/main.py --server.port 8502
```

---

## 📊 Hasil Model

### Segmentation Model (U-Net + ResNet34)

| Metric | Nilai |
|--------|-------|
| IoU | 77.88% |
| Dice Score | 87.57% |
| Accuracy | 92.29% |
| Training Time | ~2 jam |

### Classification Model (EfficientNet-B2)

| Metric | Nilai |
|--------|-------|
| Accuracy | ~26%* |
| Training Time | ~7 jam |

*Catatan: Akurasi classification rendah karena dataset synthetic (label random). Untuk akurasi lebih baik, gunakan dataset dengan label yang benar.

---

## 👥 Kontributor

| Nama | Role | GitHub |
|------|------|--------|
| [Nama 1] | Project Lead | [@username1] |
| [Nama 2] | ML Engineer | [@username2] |
| [Nama 3] | Frontend | [@username3] |

---

## 📄 License

Project ini menggunakan lisensi MIT. Lihat file [LICENSE](LICENSE) untuk detail.

---

## 🙏 Acknowledgments

- [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models.pytorch)
- [timm - PyTorch Image Models](https://github.com/huggingface/pytorch-image-models)
- [Streamlit](https://streamlit.io/)
- [Water Bodies Dataset - Kaggle](https://www.kaggle.com/datasets/franciscoescobar/satellite-images-of-water-bodies)

---

**Made with ❤️ by Tim Water Quality Analyzer**