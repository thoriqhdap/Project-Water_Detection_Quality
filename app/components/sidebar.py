#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sidebar Component"""

import streamlit as st
from pathlib import Path
from typing import Dict
from app.config import AppConfig
import torch


def render_sidebar(config: AppConfig) -> Dict:
    settings = {}
    with st.sidebar:
        st.markdown(f"<div style='text-align:center;'><h2>🌊 {config.app_name}</h2></div>", unsafe_allow_html=True)
        st.divider()
        
        st.subheader("⚙️ Settings")
        settings['threshold'] = st.slider("Segmentation Threshold", 0.1, 0.9, config.model.seg_threshold, 0.05)
        settings['min_water_ratio'] = st.slider("Min Water Ratio", 0.01, 0.3, config.min_water_ratio, 0.01)
        settings['show_visualization'] = st.checkbox("Show Visualizations", True)
        
        st.divider()
        st.subheader("📊 Model Info")
        device = "GPU" if torch.cuda.is_available() else "CPU"
        st.info(f"🖥️ Device: {device}")
        
        seg_exists = Path(config.model.seg_checkpoint).exists()
        cls_exists = Path(config.model.cls_checkpoint).exists()
        col1, col2 = st.columns(2)
        with col1:
            st.success("✓ Seg") if seg_exists else st.error("✗ Seg")
        with col2:
            st.success("✓ Cls") if cls_exists else st.error("✗ Cls")
        
        st.divider()
        st.subheader("🏷️ Classes")
        for cls, color in config.class_colors.items():
            st.markdown(f"<span style='color:{color};'>●</span> {cls}", unsafe_allow_html=True)
    
    return settings