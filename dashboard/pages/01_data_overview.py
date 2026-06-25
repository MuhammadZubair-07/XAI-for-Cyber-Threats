"""
Dashboard Page 1: Data Overview
Interactive exploration of the NSL-KDD dataset.
"""

import streamlit as st
import os
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(page_title="Data Overview", page_icon="📊", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #16213e 100%); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%); }
    [data-testid="metric-container"] { background: rgba(26, 26, 46, 0.8); border: 1px solid rgba(52, 152, 219, 0.3); border-radius: 12px; padding: 15px; }
</style>
""", unsafe_allow_html=True)

st.title("📊 Dataset Overview")
st.markdown("*Exploring the NSL-KDD Network Intrusion Detection Dataset*")

# Load data
try:
    import joblib
    data = joblib.load(os.path.join(PROJECT_ROOT, "models", "processed_data.pkl"))
    
    stats_path = os.path.join(PROJECT_ROOT, "results", "metrics", "dataset_statistics.json")
    with open(stats_path) as f:
        stats = json.load(f)
    
    has_data = True
except Exception as e:
    has_data = False
    st.warning(f"⚠️ Data not found. Run the preprocessing pipeline first.\n\nError: {e}")

if has_data:
    # ── Key Metrics ──
    st.markdown("### 📈 Key Statistics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training Samples", f"{stats['train_samples']:,}")
    c2.metric("Test Samples", f"{stats['test_samples']:,}")
    c3.metric("Features", stats['n_features'])
    c4.metric("Attack Categories", "5")
    
    st.divider()
    
    # ── Class Distribution ──
    st.markdown("### 🎯 Class Distribution")
    tab1, tab2 = st.tabs(["Binary Classification", "Multi-Class Classification"])
    
    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            # Train distribution
            train_dist = stats['train_binary_distribution']
            fig = go.Figure(data=[go.Pie(
                labels=list(train_dist.keys()),
                values=list(train_dist.values()),
                hole=0.5,
                marker_colors=['#2ecc71', '#e74c3c'],
                textinfo='label+percent+value',
                textfont_size=13,
            )])
            fig.update_layout(
                title="Training Set — Binary",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#e0e0e0',
                height=400,
                showlegend=True,
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            test_dist = stats['test_binary_distribution']
            fig = go.Figure(data=[go.Pie(
                labels=list(test_dist.keys()),
                values=list(test_dist.values()),
                hole=0.5,
                marker_colors=['#2ecc71', '#e74c3c'],
                textinfo='label+percent+value',
                textfont_size=13,
            )])
            fig.update_layout(
                title="Test Set — Binary",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#e0e0e0',
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        col1, col2 = st.columns(2)
        
        colors = ['#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#e67e22']
        
        with col1:
            train_multi = stats['train_multi_distribution']
            fig = go.Figure(data=[go.Bar(
                x=list(train_multi.keys()),
                y=list(train_multi.values()),
                marker_color=colors,
                text=[f"{v:,}" for v in train_multi.values()],
                textposition='outside',
                textfont_size=12,
            )])
            fig.update_layout(
                title="Training Set — Multi-Class",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#e0e0e0',
                height=400,
                yaxis_type="log",
                yaxis_title="Count (log scale)",
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            test_multi = stats['test_multi_distribution']
            fig = go.Figure(data=[go.Bar(
                x=list(test_multi.keys()),
                y=list(test_multi.values()),
                marker_color=colors,
                text=[f"{v:,}" for v in test_multi.values()],
                textposition='outside',
                textfont_size=12,
            )])
            fig.update_layout(
                title="Test Set — Multi-Class",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#e0e0e0',
                height=400,
                yaxis_type="log",
                yaxis_title="Count (log scale)",
            )
            st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # ── Feature Analysis ──
    st.markdown("### 🔬 Feature Analysis")
    
    # Feature statistics
    X_train = data['X_train']
    feature_names = data['feature_names']
    
    feature_stats = pd.DataFrame({
        'Feature': feature_names,
        'Mean': X_train.mean(axis=0),
        'Std': X_train.std(axis=0),
        'Min': X_train.min(axis=0),
        'Max': X_train.max(axis=0),
        'Median': np.median(X_train, axis=0),
    }).round(4)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Feature distribution selector
        selected_feature = st.selectbox("Select feature to visualize:", feature_names)
        fi = feature_names.index(selected_feature)
        
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Distribution", "By Attack Category"])
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=X_train[:, fi],
                nbinsx=50,
                marker_color='#3498db',
                opacity=0.75,
                name="All Samples"
            ), row=1, col=1
        )
        
        # By category
        y_multi = data['y_train_multi']
        categories = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
        for cat_idx, (cat_name, color) in enumerate(zip(categories, colors)):
            mask = y_multi == cat_idx
            if mask.sum() > 0:
                fig.add_trace(
                    go.Box(
                        y=X_train[mask, fi],
                        name=cat_name,
                        marker_color=color,
                    ), row=1, col=2
                )
        
        fig.update_layout(
            height=400,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0',
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("**Feature Statistics**")
        st.dataframe(
            feature_stats.set_index('Feature'),
            height=400,
            use_container_width=True
        )
    
    st.divider()
    
    # ── Correlation Heatmap ──
    st.markdown("### 🔗 Feature Correlations")
    
    n_features_corr = st.slider("Number of features to show:", 5, 41, 15)
    
    df_train = pd.DataFrame(X_train, columns=feature_names)
    
    # Use top features by variance
    variances = df_train.var().sort_values(ascending=False)
    top_features = variances.head(n_features_corr).index.tolist()
    corr = df_train[top_features].corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=top_features,
        y=top_features,
        colorscale='RdBu_r',
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate='%{text}',
        textfont={"size": 8},
    ))
    fig.update_layout(
        height=600,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0',
        title="Feature Correlation Matrix",
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # ── Sample Data Viewer ──
    st.markdown("### 📋 Sample Data")
    
    train_df = data.get('train_df')
    if train_df is not None:
        n_rows = st.slider("Rows to display:", 5, 100, 20)
        st.dataframe(train_df.head(n_rows), use_container_width=True, height=400)
