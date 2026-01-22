#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Water Quality Analyzer - Main Application"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import numpy as np
from PIL import Image

from app.config import get_config
from app.utils.model_loader import load_models, get_device
from app.utils.predictor import WaterQualityPredictor
from app.components.sidebar import render_sidebar
from app.components.results import render_results


st.set_page_config(page_title="Water Quality Analyzer", page_icon="🌊", layout="wide")

config = get_config()
settings = render_sidebar(config)

st.markdown(f"<div style='text-align:center;padding:2rem;'><h1>🌊 {config.app_name}</h1>"
            f"<p style='color:gray;'>{config.app_description}</p></div>", unsafe_allow_html=True)

seg_model, cls_model = load_models(config)

if seg_model is None and cls_model is None:
    st.error("⚠️ **No models found!** Please train models first.")
    st.stop()

predictor = WaterQualityPredictor(
    seg_model=seg_model, cls_model=cls_model, class_names=config.class_names,
    seg_input_size=config.model.seg_input_size, cls_input_size=config.model.cls_input_size,
    seg_threshold=settings.get('threshold', config.model.seg_threshold),
    min_water_ratio=settings.get('min_water_ratio', config.min_water_ratio), device=get_device()
)

st.markdown("---")
st.markdown("### 📤 Upload Image")

uploaded_file = st.file_uploader("Choose an image file", type=config.supported_formats)

if uploaded_file:
    image = np.array(Image.open(uploaded_file).convert('RGB'))
    st.markdown("### 🖼️ Input Image")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    if st.button("🔍 Analyze Water Quality", type="primary", use_container_width=True):
        with st.spinner("Analyzing image..."):
            result = predictor.analyze(image, generate_visualization=settings.get('show_visualization', True))
            st.session_state['last_result'] = result
    
    if 'last_result' in st.session_state:
        st.markdown("---")
        render_results(st.session_state['last_result'], config, settings.get('show_visualization', True))
else:
    st.info("👆 **Upload an image to get started!**")

st.markdown("---")
st.markdown(f"<div style='text-align:center;color:gray;'>{config.app_name} v{config.app_version}</div>", unsafe_allow_html=True)