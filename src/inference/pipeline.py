#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Water Quality Analysis Pipeline

Two-stage pipeline:
1. Water Segmentation - Detect and segment water regions
2. Water Quality Classification - Classify water quality
"""

from typing import Dict, Optional, Union, Tuple, List
from pathlib import Path
import numpy as np
import cv2
import torch

from .segmentation_inference import SegmentationPredictor
from .classification_inference import ClassificationPredictor


class WaterQualityPipeline:
    """
    End-to-end water quality analysis pipeline.
    
    Pipeline steps:
    1. Load and preprocess image
    2. Segment water regions
    3. Extract water-only image
    4. Classify water quality
    5. Generate visualization
    """
    
    def __init__(
        self,
        segmentation_checkpoint: str = None,
        classification_checkpoint: str = None,
        device: str = "auto",
        use_amp: bool = True,
        # Segmentation config
        seg_input_size: int = 512,
        seg_threshold: float = 0.5,
        seg_architecture: str = "unet",
        seg_encoder: str = "resnet34",
        # Classification config
        cls_input_size: int = 260,
        cls_backbone: str = "efficientnet_b2",
        cls_num_classes: int = 4,
        # Pipeline config
        min_water_ratio: float = 0.01,  # Minimum water area (1%)
        use_masked_classification: bool = True
    ):
        """
        Initialize pipeline.
        
        Args:
            segmentation_checkpoint: Path to segmentation model
            classification_checkpoint: Path to classification model
            device: Device to use
            use_amp: Use mixed precision
            seg_*: Segmentation config
            cls_*: Classification config
            min_water_ratio: Minimum water ratio to proceed
            use_masked_classification: Use masked image for classification
        """
        self.device = device
        self.min_water_ratio = min_water_ratio
        self.use_masked_classification = use_masked_classification
        
        # Initialize segmentation predictor
        self.segmentation = None
        if segmentation_checkpoint:
            from ..models.segmentation import WaterSegmentationModel
            seg_model = WaterSegmentationModel(
                architecture=seg_architecture,
                encoder_name=seg_encoder,
                encoder_weights=None
            )
            self.segmentation = SegmentationPredictor(
                model=seg_model,
                checkpoint_path=segmentation_checkpoint,
                device=device,
                use_amp=use_amp,
                input_size=seg_input_size,
                threshold=seg_threshold
            )
        
        # Initialize classification predictor
        self.classification = None
        if classification_checkpoint:
            from ..models.classification import create_classifier
            cls_model = create_classifier(
                backbone=cls_backbone,
                num_classes=cls_num_classes,
                pretrained=False
            )
            self.classification = ClassificationPredictor(
                model=cls_model,
                checkpoint_path=classification_checkpoint,
                device=device,
                use_amp=use_amp,
                input_size=cls_input_size
            )
    
    def analyze(
        self,
        image: Union[np.ndarray, str, Path],
        use_tta: bool = False,
        generate_visualization: bool = True
    ) -> Dict:
        """
        Run full analysis pipeline.
        
        Args:
            image: Input image (BGR numpy array or path)
            use_tta: Use test-time augmentation
            generate_visualization: Generate visualization images
        
        Returns:
            Dict with analysis results
        """
        # Load image
        if isinstance(image, (str, Path)):
            image_path = str(image)
            image = cv2.imread(image_path)
            if image is None:
                raise FileNotFoundError(f"Cannot load image: {image_path}")
        
        # Convert to RGB for processing
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        result = {
            'image': image_rgb,
            'image_size': image_rgb.shape[:2],
            'has_water': False,
            'water_ratio': 0.0,
            'segmentation': None,
            'classification': None,
            'visualization': None,
        }
        
        # Step 1: Segmentation
        if self.segmentation is not None:
            if use_tta:
                seg_result = self.segmentation.predict_with_tta(image_rgb)
            else:
                seg_result = self.segmentation.predict(image_rgb, return_prob=True)
            
            result['segmentation'] = seg_result
            result['water_ratio'] = seg_result['water_ratio']
            result['has_water'] = seg_result['water_ratio'] >= self.min_water_ratio
        else:
            # No segmentation - assume entire image is water
            result['has_water'] = True
            result['water_ratio'] = 1.0
        
        # Step 2: Classification (if water detected)
        if result['has_water'] and self.classification is not None:
            # Prepare input for classification
            if self.use_masked_classification and result['segmentation'] is not None:
                # Use masked image
                cls_input = self.segmentation.extract_water_region(
                    image_rgb,
                    result['segmentation']['mask'],
                    background=(0, 0, 0)
                )
            else:
                cls_input = image_rgb
            
            # Classify
            if use_tta:
                cls_result = self.classification.predict_with_tta(cls_input)
            else:
                cls_result = self.classification.predict(cls_input, top_k=4)
            
            result['classification'] = cls_result
        
        # Step 3: Generate visualization
        if generate_visualization:
            result['visualization'] = self._generate_visualization(result)
        
        return result
    
    def _generate_visualization(self, result: Dict) -> Dict[str, np.ndarray]:
        """Generate visualization images."""
        viz = {}
        
        image = result['image']
        
        # Segmentation overlay
        if result['segmentation'] is not None:
            mask = result['segmentation']['mask']
            viz['segmentation_overlay'] = self.segmentation.apply_mask_to_image(
                image, mask, alpha=0.4, color=(0, 119, 190)
            )
            viz['water_region'] = self.segmentation.extract_water_region(
                image, mask
            )
        
        # Result summary image
        if result['classification'] is not None:
            viz['result_summary'] = self._create_result_summary(result)
        
        return viz
    
    def _create_result_summary(self, result: Dict) -> np.ndarray:
        """Create summary visualization with results."""
        image = result['image'].copy()
        h, w = image.shape[:2]
        
        # Create larger canvas for text
        canvas_h = h + 120
        canvas = np.zeros((canvas_h, w, 3), dtype=np.uint8)
        canvas[:h] = image
        canvas[h:] = (40, 40, 40)  # Dark gray background for text
        
        # Add classification result
        if result['classification']:
            cls = result['classification']
            class_name = cls['class_name_display']
            confidence = cls['confidence']
            color = self.classification.get_class_color(cls['class_name'])
            
            # Draw colored bar
            bar_height = 8
            cv2.rectangle(canvas, (0, h), (w, h + bar_height), color, -1)
            
            # Text
            text = f"{class_name}: {confidence:.1%}"
            cv2.putText(
                canvas, text,
                (10, h + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255, 255, 255), 2
            )
            
            # Water ratio
            water_text = f"Water Area: {result['water_ratio']:.1%}"
            cv2.putText(
                canvas, water_text,
                (10, h + 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (200, 200, 200), 1
            )
        
        return canvas
    
    def analyze_batch(
        self,
        images: List[Union[np.ndarray, str, Path]],
        use_tta: bool = False
    ) -> List[Dict]:
        """
        Analyze multiple images.
        
        Args:
            images: List of images
            use_tta: Use test-time augmentation
        
        Returns:
            List of analysis results
        """
        results = []
        for image in images:
            result = self.analyze(image, use_tta=use_tta)
            results.append(result)
        return results
    
    def get_summary(self, result: Dict) -> str:
        """Get text summary of analysis result."""
        lines = []
        
        lines.append("=" * 50)
        lines.append("WATER QUALITY ANALYSIS RESULT")
        lines.append("=" * 50)
        
        # Segmentation
        lines.append(f"\n📊 Segmentation:")
        lines.append(f"   Water detected: {'Yes' if result['has_water'] else 'No'}")
        lines.append(f"   Water ratio: {result['water_ratio']:.1%}")
        
        # Classification
        if result['classification']:
            cls = result['classification']
            lines.append(f"\n🔍 Classification:")
            lines.append(f"   Quality: {cls['class_name_display']}")
            lines.append(f"   Confidence: {cls['confidence']:.1%}")
            lines.append(f"\n   Probabilities:")
            for name, prob in cls['probabilities'].items():
                lines.append(f"      {name}: {prob:.1%}")
            
            # Description
            desc = self.classification.get_quality_description(cls['class_name'])
            lines.append(f"\n📝 Description:")
            lines.append(f"   {desc}")
        
        lines.append("\n" + "=" * 50)
        
        return "\n".join(lines)


# Testing
if __name__ == "__main__":
    print("Testing WaterQualityPipeline...")
    
    # Create pipeline without checkpoints (for testing)
    from ..models.segmentation import WaterSegmentationModel
    from ..models.classification import create_classifier
    
    # Create models
    seg_model = WaterSegmentationModel(
        architecture="unet",
        encoder_name="resnet34",
        encoder_weights="imagenet"
    )
    
    cls_model = create_classifier(
        backbone="efficientnet_b2",
        num_classes=4,
        pretrained=True
    )
    
    # Create predictors
    seg_predictor = SegmentationPredictor(model=seg_model)
    cls_predictor = ClassificationPredictor(model=cls_model)
    
    # Create pipeline manually
    pipeline = WaterQualityPipeline.__new__(WaterQualityPipeline)
    pipeline.segmentation = seg_predictor
    pipeline.classification = cls_predictor
    pipeline.min_water_ratio = 0.01
    pipeline.use_masked_classification = True
    
    # Create dummy image
    dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Analyze
    result = pipeline.analyze(dummy_image)
    
    print(f"\nHas water: {result['has_water']}")
    print(f"Water ratio: {result['water_ratio']:.2%}")
    
    if result['classification']:
        print(f"Quality: {result['classification']['class_name']}")
        print(f"Confidence: {result['classification']['confidence']:.2%}")
    
    if result['visualization']:
        print(f"Visualizations: {list(result['visualization'].keys())}")
    
    # Print summary
    print(pipeline.get_summary(result))
    
    print("\n✓ WaterQualityPipeline test passed!")