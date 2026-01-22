import os, sys, cv2, numpy as np
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw/segmentation/water_bodies/Water Bodies Dataset")
OUTPUT_DIR = Path("data/processed/segmentation")

images_dir = RAW_DIR / "Images"
masks_dir = RAW_DIR / "Masks"

print(f"Images: {images_dir.exists()}, Masks: {masks_dir.exists()}")

image_files = list(images_dir.glob("*.jpg"))
print(f"Found {len(image_files)} images")

for split in ["train", "val", "test"]:
    (OUTPUT_DIR / split / "images").mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / split / "masks").mkdir(parents=True, exist_ok=True)

train_files, temp = train_test_split(image_files, train_size=0.7, random_state=42)
val_files, test_files = train_test_split(temp, train_size=0.5, random_state=42)

for name, files in [("train", train_files), ("val", val_files), ("test", test_files)]:
    print(f"Processing {name}: {len(files)}")
    for p in tqdm(files):
        m = masks_dir / p.name
        if not m.exists(): continue
        img = cv2.resize(cv2.imread(str(p)), (512,512))
        msk = (cv2.resize(cv2.imread(str(m),0), (512,512)) > 127).astype(np.uint8) * 255
        cv2.imwrite(str(OUTPUT_DIR/name/"images"/f"{p.stem}.png"), img)
        cv2.imwrite(str(OUTPUT_DIR/name/"masks"/f"{p.stem}.png"), msk)
print("Done!")
