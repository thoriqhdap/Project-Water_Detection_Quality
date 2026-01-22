import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm

# Source: gambar dari segmentation dataset
SOURCE_DIR = Path("data/raw/segmentation/water_bodies/Water Bodies Dataset/Images")

# Target: folder classification
TARGET_DIR = Path("data/raw/classification/water_quality_images")

# 4 kelas kualitas air
CLASSES = ["bersih", "sedikit_kotor", "kotor", "sangat_tercemar"]

# Buat folder
for cls in CLASSES:
    (TARGET_DIR / cls).mkdir(parents=True, exist_ok=True)

# Ambil semua gambar
images = list(SOURCE_DIR.glob("*.jpg")) + list(SOURCE_DIR.glob("*.png"))
print(f"Found {len(images)} images")

# Shuffle dan bagi ke 4 kelas
random.seed(42)
random.shuffle(images)

# Bagi rata ke 4 kelas
per_class = len(images) // 4

for i, cls in enumerate(CLASSES):
    start = i * per_class
    end = start + per_class if i < 3 else len(images)
    class_images = images[start:end]
    
    print(f"Copying {len(class_images)} images to {cls}/")
    for img in tqdm(class_images, desc=cls):
        shutil.copy(img, TARGET_DIR / cls / img.name)

print("Done!")
