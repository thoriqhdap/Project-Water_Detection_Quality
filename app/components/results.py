#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Results Display Component"""

import streamlit as st
import numpy as np
from typing import Dict
import plotly.graph_objects as go
from app.config import AppConfig


def render_results(result: Dict, config: AppConfig, show_visualization: bool = True):
    st.markdown("## 📊 Analysis Results")
    
    if result['has_water']:
        st.success(f"✅ Water detected ({result['water_ratio']*100:.1f}% of image)")
    else:
        st.warning(f"⚠️ Insufficient water area ({result['water_ratio']*100:.1f}%)")
        return
    
    if result.get('classification'):
        cls = result['classification']
        class_name = cls['class_name']
        confidence = cls['confidence']
        color = config.class_colors.get(class_name, "#1f77b4")
        
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,{color}33,{color}11);border:2px solid {color};
                    border-radius:10px;padding:1.5rem;text-align:center;">
            <h2 style="color:{color};margin:0;">{class_name}</h2>
            <p style="color:gray;margin:0.5rem 0 0 0;">Confidence: <strong>{confidence*100:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        st.info(f"💡 {config.class_descriptions.get(class_name, '')}")
        
        # Probability chart
        st.markdown("### 📈 Probability Distribution")
        probs = cls['probabilities']
        fig = go.Figure(go.Bar(
            x=list(probs.keys()), y=[v*100 for v in probs.values()],
            marker_color=[config.class_colors.get(c, "#1f77b4") for c in probs.keys()],
            text=[f"{v*100:.1f}%" for v in probs.values()], textposition='outside'
        ))
        fig.update_layout(yaxis_title="Probability (%)", yaxis_range=[0, 110], height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    if show_visualization and result.get('visualization'):
        st.markdown("### 🖼️ Visualizations")
        tabs = st.tabs(["Mask Overlay", "Masked Image", "Comparison"])
        with tabs[0]:
            st.image(result['visualization']['segmentation'], caption="Water Region Overlay")
        with tabs[1]:
            st.image(result['visualization']['masked'], caption="Extracted Water Region")
        with tabs[2]:
            st.image(result['visualization']['original'], caption="Original | Overlay | Masked")