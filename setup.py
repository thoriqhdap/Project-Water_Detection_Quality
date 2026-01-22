#!/usr/bin/env python
# -*- coding: utf-8 -*-
from setuptools import setup, find_packages

setup(
    name="water_quality_system",
    version="1.0.0",
    description="AI-powered water quality assessment using computer vision",
    author="Water Quality System Team",
    python_requires=">=3.10",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.8.0",
        "albumentations>=1.3.1",
        "segmentation-models-pytorch>=0.3.3",
        "timm>=0.9.0",
        "streamlit>=1.28.0",
        "PyYAML>=6.0.1",
    ],
    entry_points={
        "console_scripts": [
            "wq-train-seg=scripts.04_train_segmentation:main",
            "wq-train-cls=scripts.07_train_classification:main",
            "wq-inference=scripts.09_run_inference:main",
        ],
    },
)