"""
Dashboard Page 5: Threat Analyzer
Real-time threat analysis with XAI explanations.
Input custom network flow parameters and get predictions with explanations.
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

st.set_page_config(page_title="Threat Analyzer", page_icon="⚡", layout="wide")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #16213e 100%); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%); }
    [data-testid="metric-container"] { background: rgba(26, 26, 46, 0.8); border: 1px solid rgba(52, 152, 219, 0.3); border-radius: 12px; }
    .threat-high { color: #e74c3c; font-weight: bold; font-size: 1.5rem; }
    .threat-low { color: #2ecc71; font-weight: bold; font-size: 1.5rem; }
</style>
""", unsafe_allow_html=True)

st.title("⚡ Real-Time Threat Analyzer")
st.markdown("*Input network flow parameters to detect threats with transparent AI explanations*")

# Load models and preprocessor
try:
    import joblib
    
    data = joblib.load(os.path.join(PROJECT_ROOT, "models", "processed_data.pkl"))
    preprocessor = joblib.load(os.path.join(PROJECT_ROOT, "models", "preprocessor.pkl"))
    feature_names = data['feature_names']
    X_test = data['X_test']
    
    models = {}
    for name in ['rf_binary', 'xgb_binary']:
        path = os.path.join(PROJECT_ROOT, "models", f"{name}_model.pkl")
        if os.path.exists(path):
            models[name] = joblib.load(path)
    
    has_models = len(models) > 0
except Exception as e:
    has_models = False
    st.warning(f"⚠️ Models not found. Run the training pipeline first.\n\nError: {e}")

if has_models:
    # ── Input Mode Selection ──
    input_mode = st.radio(
        "Input Method:",
        ["📝 Manual Input", "🎲 Random Test Sample", "⚠️ Simulated Attack"],
        horizontal=True
    )
    
    st.divider()
    
    if input_mode == "📝 Manual Input":
        st.markdown("### Network Flow Parameters")
        st.markdown("*Adjust the sliders to set network flow characteristics (all values are normalized 0-1)*")
        
        # Organize features into categories
        basic_features = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
                          'land', 'wrong_fragment', 'urgent']
        content_features = ['hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
                           'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
                           'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login']
        traffic_features = ['count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate',
                           'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate']
        host_features = ['dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
                        'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
                        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
                        'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate']
        
        input_values = {}
        
        tabs = st.tabs(["🔌 Basic", "📄 Content", "🌐 Traffic", "🏠 Host"])
        
        feature_groups = [
            (tabs[0], basic_features),
            (tabs[1], content_features),
            (tabs[2], traffic_features),
            (tabs[3], host_features),
        ]
        
        for tab, features in feature_groups:
            with tab:
                cols = st.columns(3)
                for idx, feat in enumerate(features):
                    if feat in feature_names:
                        with cols[idx % 3]:
                            input_values[feat] = st.slider(
                                feat.replace('_', ' ').title(),
                                0.0, 1.0, 0.5,
                                key=f"manual_{feat}"
                            )
        
        # Build input vector
        input_vector = np.array([input_values.get(f, 0.5) for f in feature_names]).reshape(1, -1)
    
    elif input_mode == "🎲 Random Test Sample":
        sample_idx = st.number_input("Sample Index:", 0, X_test.shape[0] - 1, 
                                      value=np.random.randint(0, X_test.shape[0]))
        input_vector = X_test[sample_idx:sample_idx + 1]
        
        true_label = "Attack" if data['y_test_binary'][sample_idx] == 1 else "Normal"
        st.info(f"📋 True Label: **{true_label}**")
        
        # Show feature values
        with st.expander("View Feature Values"):
            feat_df = pd.DataFrame({
                'Feature': feature_names,
                'Value': input_vector[0].round(4)
            })
            st.dataframe(feat_df, use_container_width=True)
    
    else:  # Simulated Attack
        attack_type = st.selectbox("Attack Type:", 
            ["DoS (SYN Flood)", "Port Scan (Probe)", "Brute Force (R2L)", "Normal Traffic"])
        
        # Create attack patterns
        input_vector = np.full((1, len(feature_names)), 0.5)
        
        if "DoS" in attack_type:
            for i, f in enumerate(feature_names):
                if f in ['count', 'srv_count']:
                    input_vector[0, i] = 0.95
                elif f in ['serror_rate', 'srv_serror_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate']:
                    input_vector[0, i] = 0.92
                elif f in ['same_srv_rate']:
                    input_vector[0, i] = 0.98
                elif f in ['diff_srv_rate', 'dst_host_diff_srv_rate']:
                    input_vector[0, i] = 0.02
                elif f == 'src_bytes':
                    input_vector[0, i] = 0.01
                elif f == 'duration':
                    input_vector[0, i] = 0.0
                elif f == 'logged_in':
                    input_vector[0, i] = 0.0
        
        elif "Port Scan" in attack_type:
            for i, f in enumerate(feature_names):
                if f in ['dst_host_srv_count']:
                    input_vector[0, i] = 0.05
                elif f in ['dst_host_same_srv_rate']:
                    input_vector[0, i] = 0.1
                elif f in ['dst_host_diff_srv_rate']:
                    input_vector[0, i] = 0.85
                elif f in ['dst_host_srv_diff_host_rate']:
                    input_vector[0, i] = 0.9
                elif f == 'count':
                    input_vector[0, i] = 0.8
                elif f == 'duration':
                    input_vector[0, i] = 0.0
                elif f == 'src_bytes':
                    input_vector[0, i] = 0.0
        
        elif "Brute Force" in attack_type:
            for i, f in enumerate(feature_names):
                if f == 'num_failed_logins':
                    input_vector[0, i] = 0.95
                elif f == 'logged_in':
                    input_vector[0, i] = 0.0
                elif f == 'count':
                    input_vector[0, i] = 0.7
                elif f in ['serror_rate', 'rerror_rate']:
                    input_vector[0, i] = 0.6
        
        else:  # Normal traffic
            for i, f in enumerate(feature_names):
                if f == 'logged_in':
                    input_vector[0, i] = 1.0
                elif f in ['serror_rate', 'srv_serror_rate', 'rerror_rate']:
                    input_vector[0, i] = 0.0
                elif f == 'same_srv_rate':
                    input_vector[0, i] = 0.95
                elif f in ['dst_host_same_srv_rate']:
                    input_vector[0, i] = 0.9
                elif f == 'duration':
                    input_vector[0, i] = 0.3
    
    st.divider()
    
    # ── Analyze Button ──
    if st.button("🛡️ Analyze Threat", type="primary", use_container_width=True):
        with st.spinner("Analyzing network flow..."):
            
            # ── Predictions from all models ──
            st.markdown("## 🎯 Detection Results")
            
            predictions = {}
            cols = st.columns(len(models))
            
            for col, (model_name, model) in zip(cols, models.items()):
                proba = model.predict_proba(input_vector)[0]
                pred = model.predict(input_vector)[0]
                
                predictions[model_name] = {
                    'prediction': int(pred),
                    'probabilities': proba,
                    'label': 'Attack' if pred == 1 else 'Normal',
                    'confidence': max(proba) * 100,
                }
                
                display = model_name.replace('_binary', '').upper()
                is_attack = pred == 1
                
                with col:
                    status_color = '#e74c3c' if is_attack else '#2ecc71'
                    status_icon = '🚨' if is_attack else '✅'
                    
                    st.markdown(f"""
                    <div style="background: rgba(26, 26, 46, 0.9); border: 2px solid {status_color}; 
                                border-radius: 16px; padding: 25px; text-align: center;
                                box-shadow: 0 0 30px {status_color}33;">
                        <div style="font-size: 2.5rem;">{status_icon}</div>
                        <h3 style="color: {status_color}; margin: 10px 0 5px;">{display}</h3>
                        <div style="font-size: 1.8rem; color: {status_color}; font-weight: bold;">
                            {predictions[model_name]['label'].upper()}
                        </div>
                        <div style="color: #a0a0a0; font-size: 0.9rem;">
                            Confidence: {predictions[model_name]['confidence']:.1f}%
                        </div>
                        <div style="margin-top: 10px;">
                            <span style="color: #2ecc71;">Normal: {proba[0]:.3f}</span> | 
                            <span style="color: #e74c3c;">Attack: {proba[1]:.3f}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.divider()
            
            # ── SHAP Explanation ──
            st.markdown("## 🔍 Why This Prediction?")
            
            # Use the first available model for SHAP
            primary_model_name = list(models.keys())[0]
            primary_model = models[primary_model_name]
            
            try:
                import shap
                
                with st.spinner("Computing SHAP explanation..."):
                    explainer = shap.TreeExplainer(primary_model)
                    shap_values = explainer.shap_values(input_vector)
                    
                    if isinstance(shap_values, list) and len(shap_values) == 2:
                        sv = shap_values[1][0]
                    elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                        sv = shap_values[0, :, 1]
                    else:
                        sv = shap_values[0] if isinstance(shap_values, np.ndarray) else shap_values
                
                # Sort by absolute value
                sorted_idx = np.argsort(np.abs(sv))[::-1][:15]
                top_features = [feature_names[i] for i in sorted_idx]
                top_values = sv[sorted_idx]
                
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    fig = go.Figure(data=[go.Bar(
                        y=top_features[::-1],
                        x=top_values[::-1],
                        orientation='h',
                        marker_color=['#e74c3c' if v > 0 else '#3498db' for v in top_values[::-1]],
                        text=[f"{v:+.4f}" for v in top_values[::-1]],
                        textposition='outside',
                        textfont_size=10,
                    )])
                    
                    fig.update_layout(
                        title=f"SHAP Feature Contributions — {primary_model_name.replace('_binary', '').upper()}",
                        height=500,
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#e0e0e0',
                        xaxis_title="SHAP Value (positive → Attack, negative → Normal)",
                        margin=dict(l=200),
                    )
                    fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
                    
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.markdown("#### 📝 Explanation")
                    
                    pred = predictions[primary_model_name]
                    
                    # Generate natural language explanation
                    explanations = []
                    for feat, val in zip(top_features[:5], top_values[:5]):
                        direction = "increases" if val > 0 else "decreases"
                        threat_word = "attack" if val > 0 else "normal"
                        feat_val = input_vector[0, feature_names.index(feat)]
                        explanations.append(
                            f"• **{feat}** = {feat_val:.3f} → {direction} {threat_word} likelihood"
                        )
                    
                    st.markdown(f"""
                    **Verdict:** {pred['label']} ({pred['confidence']:.1f}% confidence)
                    
                    **Key factors:**
                    
                    {chr(10).join(explanations)}
                    """)
                    
                    if pred['label'] == 'Attack':
                        st.error("⚠️ This traffic pattern shows suspicious characteristics. Recommend further investigation.")
                    else:
                        st.success("✅ This traffic pattern appears benign based on the analyzed features.")
            
            except Exception as e:
                st.warning(f"SHAP explanation unavailable: {e}")
            
            # ── LIME Explanation ──
            st.divider()
            st.markdown("### 🍋 LIME Explanation (Cross-validation)")
            
            try:
                from lime import lime_tabular
                
                with st.spinner("Computing LIME explanation..."):
                    lime_explainer = lime_tabular.LimeTabularExplainer(
                        training_data=data['X_train'][:1000],
                        feature_names=feature_names,
                        class_names=['Normal', 'Attack'],
                        mode='classification',
                        discretize_continuous=True,
                        random_state=42,
                    )
                    
                    explanation = lime_explainer.explain_instance(
                        input_vector[0],
                        primary_model.predict_proba,
                        num_features=10,
                        num_samples=500,
                    )
                    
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
                    )])
                    fig.update_layout(
                        title="LIME Feature Contributions",
                        height=400,
                        paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(0,0,0,0)',
                        font_color='#e0e0e0',
                        xaxis_title="Contribution",
                        margin=dict(l=250),
                    )
                    fig.add_vline(x=0, line_dash="dash", line_color="rgba(255,255,255,0.3)")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.metric("LIME Fidelity (R²)", f"{explanation.score:.4f}")
            
            except Exception as e:
                st.warning(f"LIME explanation unavailable: {e}")
