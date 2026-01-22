#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prediction Utilities"""
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import numpy as np
import cv2
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.data.transforms import get_segmentation_transforms, get_classification_transforms


class WaterQualityPredictor:
    def __init__(self, seg_model, cls_model, class_names: List[str],
                 seg_input_size: int = 512, cls_input_size: int = 260,
                 seg_threshold: float = 0.5, min_water_ratio: float = 0.05, device: str = "auto"):
        self.class_names = class_names
        self.seg_input_size = seg_input_size
        self.cls_input_size = cls_input_size
        self.seg_threshold = seg_threshold
        self.min_water_ratio = min_water_ratio
        
        # Tentukan device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Pindahkan model ke device yang benar
        self.seg_model = seg_model.to(self.device) if seg_model is not None else None
        self.cls_model = cls_model.to(self.device) if cls_model is not None else None
        
        # Set eval mode
        if self.seg_model is not None:
            self.seg_model.eval()
        if self.cls_model is not None:
            self.cls_model.eval()
        
        self.seg_transform = get_segmentation_transforms(split="val", image_size=seg_input_size)
        self.cls_transform = get_classification_transforms(split="val", image_size=cls_input_size)

    def segment_water(self, image: np.ndarray) -> Tuple[np.ndarray, float]:
        if self.seg_model is None:
            return np.ones((image.shape[0], image.shape[1]), dtype=np.uint8) * 255, 1.0
        
        original_size = (image.shape[1], image.shape[0])
        
        if self.seg_transform:
            transformed = self.seg_transform(image=image, mask=np.zeros_like(image[:, :, 0]))
            image_tensor = transformed['image']
        else:
            image_resized = cv2.resize(image, (self.seg_input_size, self.seg_input_size))
            image_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
        
        # Pindahkan ke device yang benar
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.seg_model(image_tensor)
            prob = torch.sigmoid(output)
            pred_mask = (prob > self.seg_threshold).float()
        
        mask = pred_mask.squeeze().cpu().numpy()
        mask_resized = cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_uint8 = (mask_resized * 255).astype(np.uint8)
        mask_cleaned = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
        mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
        
        return mask_cleaned, np.mean(mask_cleaned > 127)

    def classify_water(self, image: np.ndarray, mask: np.ndarray) -> Dict:
        if self.cls_model is None:
            return {"class_name": "Unknown", "class_id": -1, "confidence": 0.0, "probabilities": {}}
        
        masked_image = cv2.bitwise_and(image, image, mask=(mask > 127).astype(np.uint8))
        
        if self.cls_transform:
            transformed = self.cls_transform(image=masked_image)
            image_tensor = transformed['image']
        else:
            image_resized = cv2.resize(masked_image, (self.cls_input_size, self.cls_input_size))
            image_tensor = torch.from_numpy(image_resized).permute(2, 0, 1).float() / 255.0
        
        # Pindahkan ke device yang benar
        image_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.cls_model(image_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, pred_class = torch.max(probs, dim=1)
        
        class_id = pred_class.item()
        class_name = self.class_names[class_id] if class_id < len(self.class_names) else "Unknown"
        
        probabilities = {self.class_names[i]: probs[0, i].item() for i in range(len(self.class_names))}
        
        return {
            "class_name": class_name,
            "class_id": class_id,
            "confidence": confidence.item(),
            "probabilities": probabilities
        }

    def analyze(self, image: np.ndarray, generate_visualization: bool = True) -> Dict:
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        mask, water_ratio = self.segment_water(image)
        
        result = {
            "has_water": water_ratio >= self.min_water_ratio,
            "water_ratio": water_ratio,
            "mask": mask,
            "classification": None,
            "visualization": None
        }
        
        if result["has_water"]:
            result["classification"] = self.classify_water(image, mask)
        
        if generate_visualization:
            result["visualization"] = self.create_visualization(image, mask, result["classification"])
        
        return result

    def create_visualization(self, image: np.ndarray, mask: np.ndarray, classification: Optional[Dict]) -> Dict:
        visualizations = {}
        
        visualizations["original"] = image.copy()
        
        overlay = image.copy()
        mask_colored = np.zeros_like(image)
        mask_colored[mask > 127] = [0, 255, 0]
        overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
        visualizations["segmentation"] = overlay
        
        masked = cv2.bitwise_and(image, image, mask=(mask > 127).astype(np.uint8))
        visualizations["masked"] = masked
        
        return visualizations
