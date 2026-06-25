"""
XAI Cybersecurity Threat Detection — Interactive Dashboard
Main Streamlit application with multi-page navigation.
"""

import streamlit as st
import os
import sys

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# ─────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="XAI Threat Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'About': "# Explainable AI for Cybersecurity Threat Detection\nAn interactive dashboard for analyzing network intrusions with transparent AI."
    }
)

# ─────────────────────────────────────────────────────────
# Custom CSS for Premium Dark Theme
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%);
        border-right: 1px solid rgba(52, 152, 219, 0.2);
    }
    
    /* Headers */
    h1, h2, h3 {
        background: linear-gradient(90deg, #3498db, #2ecc71);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    /* Metric cards */
    [data-testid="metric-container"] {
        background: rgba(26, 26, 46, 0.8);
        border: 1px solid rgba(52, 152, 219, 0.3);
        border-radius: 12px;
        padding: 15px;
        backdrop-filter: blur(10px);
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: rgba(15, 15, 35, 0.6);
        border-radius: 10px;
        padding: 5px;
    }
    
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #a0a0a0;
        font-weight: 600;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3498db, #2980b9);
        color: white !important;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: rgba(26, 26, 46, 0.6);
        border-radius: 8px;
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, rgba(52, 152, 219, 0.1), rgba(46, 204, 113, 0.1));
        border: 1px solid rgba(52, 152, 219, 0.3);
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
    }
    
    /* Glow effect for important elements */
    .glow {
        box-shadow: 0 0 20px rgba(52, 152, 219, 0.3);
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: #666;
        font-size: 0.85rem;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        height: 8px;
    }
    ::-webkit-scrollbar-track {
        background: #1a1a2e;
    }
    ::-webkit-scrollbar-thumb {
        background: #3498db;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 20px 0;">
        <h1 style="font-size: 2.5rem; margin: 0; background: linear-gradient(90deg, #3498db, #2ecc71); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">🛡️</h1>
        <h2 style="font-size: 1.2rem; margin: 5px 0; background: linear-gradient(90deg, #3498db, #2ecc71); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">XAI Threat Detection</h2>
        <p style="color: #888; font-size: 0.8rem;">Explainable AI for Cybersecurity</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("""
    <div style="padding: 10px; background: rgba(52, 152, 219, 0.1); border-radius: 8px; border: 1px solid rgba(52, 152, 219, 0.2); margin-top: 20px;">
        <p style="color: #a0a0a0; font-size: 0.8rem; margin: 0;">
            <strong style="color: #3498db;">Dataset:</strong> NSL-KDD<br>
            <strong style="color: #2ecc71;">Models:</strong> RF, XGBoost, MLP<br>
            <strong style="color: #f39c12;">XAI:</strong> SHAP + LIME
        </p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────
# Main Landing Page
# ─────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align: center; padding: 40px 20px;">
    <h1 style="font-size: 2.8rem; background: linear-gradient(90deg, #3498db, #2ecc71, #f39c12); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 10px;">
        Explainable AI for Cybersecurity Threat Detection
    </h1>
    <p style="color: #a0a0a0; font-size: 1.1rem; max-width: 800px; margin: 0 auto;">
        An intelligent, transparent system for detecting network intrusions using machine learning
        with SHAP and LIME explanations for every prediction.
    </p>
</div>
""", unsafe_allow_html=True)

# Feature cards
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="info-box" style="text-align: center;">
        <div style="font-size: 2rem;">📊</div>
        <h3 style="font-size: 1rem;">Data Overview</h3>
        <p style="color: #a0a0a0; font-size: 0.8rem;">Explore the NSL-KDD dataset with interactive visualizations</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-box" style="text-align: center;">
        <div style="font-size: 2rem;">🎯</div>
        <h3 style="font-size: 1rem;">Model Performance</h3>
        <p style="color: #a0a0a0; font-size: 0.8rem;">Compare RF, XGBoost, and MLP classifiers</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-box" style="text-align: center;">
        <div style="font-size: 2rem;">🔍</div>
        <h3 style="font-size: 1rem;">XAI Explanations</h3>
        <p style="color: #a0a0a0; font-size: 0.8rem;">SHAP & LIME explanations for transparent AI</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="info-box" style="text-align: center;">
        <div style="font-size: 2rem;">⚡</div>
        <h3 style="font-size: 1rem;">Threat Analyzer</h3>
        <p style="color: #a0a0a0; font-size: 0.8rem;">Real-time threat analysis with explanations</p>
    </div>
    """, unsafe_allow_html=True)

st.divider()

# Quick status
st.markdown("### 🚀 System Status")

# Check what's available
status_items = {
    "Preprocessed Data": os.path.exists(os.path.join(PROJECT_ROOT, "models", "processed_data.pkl")),
    "Random Forest Model": os.path.exists(os.path.join(PROJECT_ROOT, "models", "rf_binary_model.pkl")),
    "XGBoost Model": os.path.exists(os.path.join(PROJECT_ROOT, "models", "xgb_binary_model.pkl")),
    "MLP Model": os.path.exists(os.path.join(PROJECT_ROOT, "models", "mlp_binary_model.keras")),
    "SHAP Values": os.path.exists(os.path.join(PROJECT_ROOT, "models", "shap_values.pkl")),
    "Evaluation Results": os.path.exists(os.path.join(PROJECT_ROOT, "results", "metrics", "evaluation_results.json")),
}

cols = st.columns(3)
for idx, (item, status) in enumerate(status_items.items()):
    with cols[idx % 3]:
        icon = "✅" if status else "⏳"
        st.markdown(f"{icon} **{item}**")

if not all(status_items.values()):
    st.info("💡 **Tip:** Run the pipeline scripts to generate all components. Use the sidebar to navigate to different analysis pages.")

# Footer
st.markdown("""
<div class="footer">
    <p>🛡️ Explainable AI for Cybersecurity Threat Detection | Information Security Project</p>
</div>
""", unsafe_allow_html=True)
