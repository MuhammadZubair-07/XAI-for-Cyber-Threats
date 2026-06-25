"""
Dashboard Page 4: LIME Explanations
Interactive LIME explanations for individual predictions.
"""

import streamlit as st
import os
import sys
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(page_title="LIME Explanations", page_icon="🍋", layout="wide")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #16213e 100%); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%); }
    [data-testid="metric-container"] { background: rgba(26, 26, 46, 0.8); border: 1px solid rgba(52, 152, 219, 0.3); border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

st.title("🍋 LIME Explanations")
st.markdown("*Local Interpretable Model-agnostic Explanations*")

st.info("""
**LIME** explains individual predictions by creating a simple, interpretable model 
around each specific instance. It perturbs the input and observes how predictions change.
- 🟢 **Green bars** = features pushing toward Attack
- 🔴 **Red bars** = features pushing toward Normal
""")

# Load data and models
try:
    import joblib
    from lime import lime_tabular
    
    data = joblib.load(os.path.join(PROJECT_ROOT, "models", "processed_data.pkl"))
    feature_names = data['feature_names']
    X_train = data['X_train']
    X_test = data['X_test']
    y_test_binary = data['y_test_binary']
    
    # Load models
    models = {}
    for name in ['rf_binary', 'xgb_binary']:
        path = os.path.join(PROJECT_ROOT, "models", f"{name}_model.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    
    has_data = True
except Exception as e:
    has_data = False
    st.warning(f"⚠️ Data or models not found. Run the pipeline first.\n\nError: {e}")

if has_data and models:
    # ── Model & Sample Selection ──
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        selected_model = st.selectbox(
            "Select Model:",
            list(models.keys()),
            format_func=lambda x: x.replace('_binary', '').upper()
        )
    
    with col2:
        sample_idx = st.number_input("Sample Index:", 0, X_test.shape[0] - 1, 0)
    
    with col3:
        num_features = st.slider("Number of features:", 5, 20, 10)
    
    true_label = "Attack" if y_test_binary[sample_idx] == 1 else "Normal"
    st.markdown(f"**True Label:** `{true_label}` | **Sample Index:** `{sample_idx}`")
    
    st.divider()
    
    # ── Generate LIME Explanation ──
    if st.button("🔍 Generate LIME Explanation", type="primary", use_container_width=True):
        with st.spinner("Generating LIME explanation... (this may take a few seconds)"):
            # Create LIME explainer
            explainer = lime_tabular.LimeTabularExplainer(
                training_data=X_train,
                feature_names=feature_names,
                class_names=['Normal', 'Attack'],
                mode='classification',
                discretize_continuous=True,
                random_state=42,
            )
            
            model = models[selected_model]
            instance = X_test[sample_idx]
            
            explanation = explainer.explain_instance(
                instance,
                model.predict_proba,
                num_features=num_features,
                num_samples=1000,
            )
            
            # ── Visualization ──
            col1, col2 = st.columns([3, 1])
            
            with col1:
                # Feature contribution chart
                features_weights = explanation.as_list()
                features = [fw[0] for fw in features_weights]
                weights = [fw[1] for fw in features_weights]
                
                fig = go.Figure(data=[go.Bar(
                    y=features[::-1],
                    x=weights[::-1],
                    orientation='h',
                    marker_color=['#2ecc71' if w > 0 else '#e74c3c' for w in weights[::-1]],
                    text=[f"{w:+.4f}" for w in weights[::-1]],
                    textposition='outside',
                    textfont_size=10,
                )])
                
                pred_class = 'Attack' if np.argmax(explanation.predict_proba) == 1 else 'Normal'
                pred_conf = max(explanation.predict_proba) * 100
                
                fig.update_layout(
                    title=f"LIME Explanation — {selected_model.replace('_binary', '').upper()}<br>"
                          f"<sub>Predicted: {pred_class} ({pred_conf:.1f}%) | True: {true_label}</sub>",
                    height=500,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#e0e0e0',
                    xaxis_title="Feature Contribution",
                    margin=dict(l=250),
                )
                fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                # Prediction probabilities
                st.markdown("#### Prediction")
                
                probs = explanation.predict_proba
                
                fig = go.Figure(data=[go.Bar(
                    x=['Normal', 'Attack'],
                    y=probs,
                    marker_color=['#2ecc71', '#e74c3c'],
                    text=[f"{p:.3f}" for p in probs],
                    textposition='outside',
                    textfont_size=13,
                )])
                fig.update_layout(
                    height=250,
                    paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)',
                    font_color='#e0e0e0',
                    yaxis_range=[0, 1.15],
                    yaxis_title="Probability",
                    margin=dict(t=10),
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Explanation fidelity
                st.metric("Explanation Fidelity (R²)", f"{explanation.score:.4f}")
                
                # Intercept
                st.metric("Intercept", f"{explanation.intercept[1]:.4f}")
            
            st.divider()
            
            # ── Feature Values Table ──
            st.markdown("#### 📋 Instance Feature Values")
            
            instance_df = pd.DataFrame({
                'Feature': feature_names,
                'Value': instance.round(4),
                'Contribution': [0.0] * len(feature_names),
            })
            
            # Map contributions
            for feat_rule, weight in features_weights:
                for i, fn in enumerate(feature_names):
                    if fn in feat_rule:
                        instance_df.loc[i, 'Contribution'] = weight
                        break
            
            instance_df = instance_df.sort_values('Contribution', key=abs, ascending=False)
            
            st.dataframe(
                instance_df.style.background_gradient(
                    cmap='RdYlGn', subset=['Contribution'], vmin=-0.5, vmax=0.5
                ).format({'Value': '{:.4f}', 'Contribution': '{:+.4f}'}),
                use_container_width=True,
                height=400,
            )
    
    st.divider()
    
    # ── Pregenerated LIME Figures ──
    st.markdown("### 🖼️ Pregenerated LIME Visualizations")
    
    figures_dir = os.path.join(PROJECT_ROOT, "results", "figures")
    if os.path.exists(figures_dir):
        lime_figs = sorted([f for f in os.listdir(figures_dir) if f.startswith('lime_') and f.endswith('.png')])
        
        if lime_figs:
            selected_fig = st.selectbox("Select visualization:", lime_figs)
            st.image(os.path.join(figures_dir, selected_fig), use_container_width=True)
        else:
            st.info("No pregenerated LIME figures found. Click 'Generate LIME Explanation' above.")
