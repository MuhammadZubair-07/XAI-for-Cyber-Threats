"""
Dashboard Page 3: SHAP Explanations
Interactive SHAP visualizations for model interpretability.
"""

import streamlit as st
import os
import sys
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(page_title="SHAP Explanations", page_icon="🔍", layout="wide")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #16213e 100%); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%); }
    [data-testid="metric-container"] { background: rgba(26, 26, 46, 0.8); border: 1px solid rgba(52, 152, 219, 0.3); border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

st.title("🔍 SHAP Explanations")
st.markdown("*SHapley Additive exPlanations — Understanding global and local feature importance*")

st.info("""
**SHAP** (SHapley Additive exPlanations) uses game theory to explain model predictions.
- **Global explanations** show which features are most important overall
- **Local explanations** show why a specific prediction was made
""")

# Load SHAP data
try:
    import joblib
    
    data = joblib.load(os.path.join(PROJECT_ROOT, "models", "processed_data.pkl"))
    feature_names = data['feature_names']
    X_test = data['X_test']
    y_test_binary = data['y_test_binary']
    
    shap_values = joblib.load(os.path.join(PROJECT_ROOT, "models", "shap_values.pkl"))
    has_shap = True
except Exception as e:
    has_shap = False
    st.warning(f"⚠️ SHAP data not found. Run `python src/xai_shap.py` first.\n\nError: {e}")

if has_shap:
    # ── Model Selection ──
    available_models = list(shap_values.keys())
    selected_model = st.selectbox(
        "Select Model:",
        available_models,
        format_func=lambda x: x.replace('_', ' ').upper()
    )
    
    sv = shap_values[selected_model]
    
    st.divider()
    
    # ── Global Feature Importance ──
    st.markdown("### 🌐 Global Feature Importance")
    st.markdown("*Which features matter most across all predictions?*")
    
    # Compute mean |SHAP values|
    if isinstance(sv, list):
        if len(sv) == 2:
            importance = np.abs(sv[1]).mean(axis=0)
        else:
            importance = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        n_samples = len(sv[0]) if len(sv) > 0 else 0
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        if sv.shape[2] == 2: # Binary classification
            importance = np.abs(sv[:, :, 1]).mean(axis=0)
        else:
            importance = np.abs(sv).mean(axis=(0, 2))
        n_samples = sv.shape[0]
    else:
        importance = np.abs(sv).mean(axis=0)
        n_samples = sv.shape[0]
    
    # Top N slider
    n_features = st.slider("Number of features to display:", 5, min(41, len(feature_names)), 15)
    
    # Sort and select top features
    top_indices = np.argsort(importance)[-n_features:][::-1]
    top_features = [feature_names[int(i)] for i in top_indices]
    top_importance = importance[top_indices]
    
    col1, col2 = st.columns([3, 2])
    
    with col1:
        # Bar chart
        fig = go.Figure(data=[go.Bar(
            y=top_features[::-1],
            x=top_importance[::-1],
            orientation='h',
            marker=dict(
                color=top_importance[::-1],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Importance"),
            ),
            text=[f"{v:.4f}" for v in top_importance[::-1]],
            textposition='outside',
            textfont_size=10,
        )])
        fig.update_layout(
            title=f"Mean |SHAP Value| — {selected_model.replace('_', ' ').upper()}",
            height=500,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0',
            xaxis_title="Mean |SHAP Value|",
            margin=dict(l=150),
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Summary table
        summary_df = pd.DataFrame({
            'Rank': range(1, n_features + 1),
            'Feature': top_features,
            'Mean |SHAP|': top_importance.round(4),
        })
        st.dataframe(summary_df, use_container_width=True, height=450)
    
    st.divider()
    
    # ── SHAP Beeswarm (Dot Plot) ──
    st.markdown("### 🐝 SHAP Beeswarm Plot")
    st.markdown("*Each dot = one sample. Color = feature value (red=high, blue=low). Position = SHAP value.*")
    
    # Build beeswarm data manually with Plotly
    if isinstance(sv, list):
        sv_plot = sv[1] if len(sv) == 2 else sv[0]
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv_plot = sv[:, :, 1] if sv.shape[2] == 2 else sv[:, :, 0]
    else:
        sv_plot = sv
    
    X_plot = X_test[:sv_plot.shape[0]]
    
    top_k = min(15, len(feature_names))
    top_idx = np.argsort(np.abs(sv_plot).mean(axis=0))[-top_k:][::-1]
    
    fig = go.Figure()
    
    for rank, fi in enumerate(top_idx):
        shap_vals = sv_plot[:, fi]
        feat_vals = X_plot[:, fi]
        
        # Normalize feature values for color mapping
        fmin, fmax = feat_vals.min(), feat_vals.max()
        if fmax - fmin > 0:
            feat_norm = (feat_vals - fmin) / (fmax - fmin)
        else:
            feat_norm = np.zeros_like(feat_vals)
        
        # Add jitter for beeswarm effect
        jitter = np.random.normal(0, 0.15, size=len(shap_vals))
        
        fig.add_trace(go.Scatter(
            x=shap_vals,
            y=np.full_like(shap_vals, top_k - 1 - rank) + jitter,
            mode='markers',
            marker=dict(
                size=3,
                color=feat_norm,
                colorscale='RdBu_r',
                opacity=0.6,
                showscale=(rank == 0),
                colorbar=dict(title="Feature Value", len=0.5),
            ),
            name=feature_names[fi],
            showlegend=False,
            hovertemplate=f"{feature_names[fi]}<br>SHAP: %{{x:.4f}}<br>Value: %{{marker.color:.3f}}<extra></extra>",
        ))
    
    fig.update_layout(
        height=600,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0',
        xaxis_title="SHAP Value (impact on prediction)",
        yaxis=dict(
            tickvals=list(range(top_k)),
            ticktext=[feature_names[i] for i in top_idx][::-1],
        ),
        title="SHAP Beeswarm Plot",
    )
    fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # ── Local Explanation (Single Sample) ──
    st.markdown("### 🎯 Local Explanation — Single Sample")
    st.markdown("*Understand why the model made a specific prediction*")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        sample_idx = st.number_input("Sample Index:", 0, n_samples - 1, 0)
        
        true_label = "Attack" if y_test_binary[sample_idx] == 1 else "Normal"
        st.markdown(f"**True Label:** `{true_label}`")
        
        # Show feature values
        st.markdown("**Feature Values:**")
        sample_df = pd.DataFrame({
            'Feature': feature_names,
            'Value': X_test[sample_idx].round(4),
        })
        st.dataframe(sample_df, height=300, use_container_width=True)
    
    with col2:
        # Waterfall-style plot
        if isinstance(sv, list):
            sv_sample = sv[1][sample_idx] if len(sv) == 2 and sample_idx < len(sv[1]) else sv[0][sample_idx]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv_sample = sv[sample_idx, :, 1] if sv.shape[2] == 2 else sv[sample_idx, :, 0]
        else:
            sv_sample = sv[sample_idx]
        
        # Top contributing features for this sample
        sorted_idx = np.argsort(np.abs(sv_sample))[::-1][:15]
        
        features_sorted = [feature_names[i] for i in sorted_idx]
        values_sorted = sv_sample[sorted_idx]
        
        fig = go.Figure(data=[go.Bar(
            y=features_sorted[::-1],
            x=values_sorted[::-1],
            orientation='h',
            marker_color=['#e74c3c' if v > 0 else '#3498db' for v in values_sorted[::-1]],
            text=[f"{v:+.4f}" for v in values_sorted[::-1]],
            textposition='outside',
            textfont_size=10,
        )])
        
        fig.update_layout(
            title=f"SHAP Values for Sample {sample_idx} (True: {true_label})",
            height=500,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0',
            xaxis_title="SHAP Value",
            margin=dict(l=180),
        )
        fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
        
        st.plotly_chart(fig, use_container_width=True)
    
    # ── Pregenerated Figures ──
    st.divider()
    st.markdown("### 🖼️ Pregenerated SHAP Visualizations")
    
    figures_dir = os.path.join(PROJECT_ROOT, "results", "figures")
    if os.path.exists(figures_dir):
        shap_figs = sorted([f for f in os.listdir(figures_dir) if f.startswith('shap_') and f.endswith('.png')])
        
        if shap_figs:
            selected_fig = st.selectbox("Select visualization:", shap_figs)
            st.image(os.path.join(figures_dir, selected_fig), use_container_width=True)
        else:
            st.info("No pregenerated SHAP figures found.")
