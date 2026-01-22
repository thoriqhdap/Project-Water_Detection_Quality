#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dataset Download Script

Download datasets dari Kaggle dan sumber lain.
"""

import os
import sys
import argparse
import zipfile
import shutil
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from kaggle.api.kaggle_api_extended import KaggleApi
    KAGGLE_AVAILABLE = True
except ImportError:
    KAGGLE_AVAILABLE = False
    print("Warning: Kaggle API not available")

from tqdm import tqdm
import requests


# ============================================================================
# DATASET CONFIGURATIONS
# ============================================================================

SEGMENTATION_DATASETS = {
    "water_bodies": {
        "source": "kaggle",
        "dataset": "franciscoescobar/satellite-images-of-water-bodies",
        "description": "Satellite images of water bodies",
        "size": "~500MB",
    },
    "water_segmentation": {
        "source": "kaggle",
        "dataset": "gvclsu/water-segmentation-dataset",
        "description": "Water segmentation dataset",
        "size": "~300MB",
    },
    "semantic_drone": {
        "source": "kaggle",
        "dataset": "bulentsiyah/semantic-drone-dataset",
        "description": "Drone imagery with water classes",
        "size": "~1GB",
    },
}

CLASSIFICATION_DATASETS = {
    "clean_dirty": {
        "source": "kaggle",
        "dataset": "muhammadardiputra/clean-and-dirty-water-classification",
        "description": "Clean and dirty water images",
        "size": "~200MB",
    },
    "water_quality": {
        "source": "kaggle",
        "dataset": "msambare/water-quality-image-classification",
        "description": "Water quality multiclass",
        "size": "~150MB",
    },
    "pollution_images": {
        "source": "kaggle",
        "dataset": "saumyapatel/water-pollution-image-dataset",
        "description": "Water pollution dataset",
        "size": "~100MB",
    },
}


# ============================================================================
# DOWNLOAD FUNCTIONS
# ============================================================================

def download_from_kaggle(
    dataset: str,
    output_dir: Path,
    unzip: bool = True
) -> bool:
    """
    Download dataset from Kaggle.
    
    Args:
        dataset: Kaggle dataset identifier (user/dataset-name)
        output_dir: Output directory
        unzip: Whether to unzip after download
    
    Returns:
        Success status
    """
    if not KAGGLE_AVAILABLE:
        print("✗ Kaggle API not available")
        return False
    
    try:
        api = KaggleApi()
        api.authenticate()
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"  Downloading {dataset}...")
        api.dataset_download_files(
            dataset,
            path=str(output_dir),
            unzip=unzip,
            quiet=False
        )
        
        print(f"  ✓ Downloaded to {output_dir}")
        return True
    
    except Exception as e:
        print(f"  ✗ Download failed: {e}")
        return False


def download_from_url(
    url: str,
    output_path: Path,
    chunk_size: int = 8192
) -> bool:
    """
    Download file from URL with progress bar.
    
    Args:
        url: Download URL
        output_path: Output file path
        chunk_size: Download chunk size
    
    Returns:
        Success status
    """
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=output_path.name) as pbar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        return True
    
    except Exception as e:
        print(f"  ✗ Download failed: {e}")
        return False


def extract_zip(zip_path: Path, output_dir: Path) -> bool:
    """Extract zip file."""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        print(f"  ✓ Extracted to {output_dir}")
        return True
    except Exception as e:
        print(f"  ✗ Extraction failed: {e}")
        return False


# ============================================================================
# MAIN DOWNLOAD FUNCTIONS
# ============================================================================

def download_segmentation_datasets(
    output_dir: Path,
    datasets: List[str] = None
) -> Dict[str, bool]:
    """Download segmentation datasets."""
    print("\n" + "=" * 50)
    print("DOWNLOADING SEGMENTATION DATASETS")
    print("=" * 50)
    
    output_dir = output_dir / "segmentation"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if datasets is None:
        datasets = list(SEGMENTATION_DATASETS.keys())
    
    results = {}
    
    for name in datasets:
        if name not in SEGMENTATION_DATASETS:
            print(f"\n⚠ Unknown dataset: {name}")
            continue
        
        config = SEGMENTATION_DATASETS[name]
        print(f"\n📦 {name}")
        print(f"   {config['description']} ({config['size']})")
        
        dataset_dir = output_dir / name
        
        if config["source"] == "kaggle":
            success = download_from_kaggle(
                config["dataset"],
                dataset_dir,
                unzip=True
            )
        else:
            success = False
            print(f"  ⚠ Unsupported source: {config['source']}")
        
        results[name] = success
    
    return results


def download_classification_datasets(
    output_dir: Path,
    datasets: List[str] = None
) -> Dict[str, bool]:
    """Download classification datasets."""
    print("\n" + "=" * 50)
    print("DOWNLOADING CLASSIFICATION DATASETS")
    print("=" * 50)
    
    output_dir = output_dir / "classification"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if datasets is None:
        datasets = list(CLASSIFICATION_DATASETS.keys())
    
    results = {}
    
    for name in datasets:
        if name not in CLASSIFICATION_DATASETS:
            print(f"\n⚠ Unknown dataset: {name}")
            continue
        
        config = CLASSIFICATION_DATASETS[name]
        print(f"\n📦 {name}")
        print(f"   {config['description']} ({config['size']})")
        
        dataset_dir = output_dir / name
        
        if config["source"] == "kaggle":
            success = download_from_kaggle(
                config["dataset"],
                dataset_dir,
                unzip=True
            )
        else:
            success = False
            print(f"  ⚠ Unsupported source: {config['source']}")
        
        results[name] = success
    
    return results


def print_download_summary(results: Dict[str, bool]):
    """Print download summary."""
    print("\n" + "=" * 50)
    print("DOWNLOAD SUMMARY")
    print("=" * 50)
    
    success = [name for name, status in results.items() if status]
    failed = [name for name, status in results.items() if not status]
    
    print(f"\n✓ Downloaded: {len(success)}")
    for name in success:
        print(f"  - {name}")
    
    if failed:
        print(f"\n✗ Failed: {len(failed)}")
        for name in failed:
            print(f"  - {name}")
    
    print("\n" + "=" * 50)


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Download water quality datasets")
    
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="data/raw",
        help="Output directory"
    )
    parser.add_argument(
        "--segmentation", "-s",
        nargs="*",
        help="Segmentation datasets to download (empty = all)"
    )
    parser.add_argument(
        "--classification", "-c",
        nargs="*",
        help="Classification datasets to download (empty = all)"
    )
    parser.add_argument(
        "--all", "-a",
        action="store_true",
        help="Download all datasets"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List available datasets"
    )
    
    args = parser.parse_args()
    
    # List datasets
    if args.list:
        print("\nSegmentation datasets:")
        for name, config in SEGMENTATION_DATASETS.items():
            print(f"  {name}: {config['description']} ({config['size']})")
        
        print("\nClassification datasets:")
        for name, config in CLASSIFICATION_DATASETS.items():
            print(f"  {name}: {config['description']} ({config['size']})")
        
        return 0
    
    output_dir = Path(args.output_dir)
    all_results = {}
    
    # Download segmentation datasets
    if args.all or args.segmentation is not None:
        datasets = args.segmentation if args.segmentation else None
        results = download_segmentation_datasets(output_dir, datasets)
        all_results.update(results)
    
    # Download classification datasets
    if args.all or args.classification is not None:
        datasets = args.classification if args.classification else None
        results = download_classification_datasets(output_dir, datasets)
        all_results.update(results)
    
    # Print summary
    if all_results:
        print_download_summary(all_results)
    else:
        print("\nNo datasets specified. Use --help for usage.")
        print("Examples:")
        print("  python scripts/01_download_data.py --all")
        print("  python scripts/01_download_data.py --segmentation water_bodies")
        print("  python scripts/01_download_data.py --classification clean_dirty")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())