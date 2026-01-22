"""
Models module - Segmentation and Classification models
"""

from .segmentation import (
    WaterSegmentationModel,
    create_segmentation_model,
)
from .classification import (
    WaterQualityClassifier,
    create_classifier,
)

__all__ = [
    "WaterSegmentationModel",
    "create_segmentation_model",
    "WaterQualityClassifier", 
    "create_classifier",
]