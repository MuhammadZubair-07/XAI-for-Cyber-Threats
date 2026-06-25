"""
Dashboard Page 2: Model Performance
Compare performance metrics across all trained models.
"""

import streamlit as st
import os
import sys
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

st.set_page_config(page_title="Model Performance", page_icon="🎯", layout="wide")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0a0a1a 0%, #1a1a2e 50%, #16213e 100%); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%); }
    [data-testid="metric-container"] { background: rgba(26, 26, 46, 0.8); border: 1px solid rgba(52, 152, 219, 0.3); border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

st.title("🎯 Model Performance")
st.markdown("*Comparing Random Forest, XGBoost, and MLP classifiers*")

# Load results
try:
    results_path = os.path.join(PROJECT_ROOT, "results", "metrics", "evaluation_results.json")
    with open(results_path) as f:
        results = json.load(f)
    
    meta_path = os.path.join(PROJECT_ROOT, "results", "metrics", "training_metadata.json")
    with open(meta_path) as f:
        metadata = json.load(f)
    
    has_results = True
except Exception as e:
    has_results = False
    st.warning(f"⚠️ Evaluation results not found. Run the evaluation pipeline first.\n\nError: {e}")

if has_results:
    # ── Task Selection ──
    task = st.radio("Classification Task:", ["Binary (Normal/Attack)", "Multi-Class (5 Categories)"],
                    horizontal=True)
    task_key = "binary" if "Binary" in task else "multi"
    
    # Filter results for selected task
    task_results = {k: v for k, v in results.items() if task_key in k}
    
    if not task_results:
        st.warning("No results found for this task.")
        st.stop()
    
    st.divider()
    
    # ── Key Metrics Cards ──
    st.markdown("### 📊 Performance Summary")
    
    model_names = list(task_results.keys())
    cols = st.columns(len(model_names))
    
    colors = {'rf': '#3498db', 'xgb': '#e74c3c', 'mlp': '#2ecc71'}
    
    for col, model_name in zip(cols, model_names):
        m = task_results[model_name]['metrics']
        display = model_name.replace(f'_{task_key}', '').upper()
        model_type = model_name.split('_')[0]
        color = colors.get(model_type, '#f39c12')
        
        with col:
            st.markdown(f"""
            <div style="background: rgba(26, 26, 46, 0.8); border: 2px solid {color}; border-radius: 12px; padding: 20px; text-align: center;">
                <h3 style="color: {color}; margin: 0; font-size: 1.3rem;">{display}</h3>
            </div>
            """, unsafe_allow_html=True)
            
            st.metric("Accuracy", f"{m['accuracy']:.4f}")
            st.metric("F1-Score (Weighted)", f"{m['f1_weighted']:.4f}")
            st.metric("Precision", f"{m['precision_weighted']:.4f}")
            st.metric("Recall", f"{m['recall_weighted']:.4f}")
            if m.get('roc_auc'):
                st.metric("ROC AUC", f"{m['roc_auc']:.4f}")
    
    st.divider()
    
    # ── Metrics Comparison Bar Chart ──
    st.markdown("### 📊 Metrics Comparison")
    
    metrics_to_plot = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    fig = go.Figure()
    
    for model_name in model_names:
        m = task_results[model_name]['metrics']
        display = model_name.replace(f'_{task_key}', '').upper()
        model_type = model_name.split('_')[0]
        color = colors.get(model_type, '#f39c12')
        
        values = [m[metric] for metric in metrics_to_plot]
        
        fig.add_trace(go.Bar(
            x=metric_labels,
            y=values,
            name=display,
            marker_color=color,
            text=[f"{v:.4f}" for v in values],
            textposition='outside',
            textfont_size=11,
        ))
    
    fig.update_layout(
        barmode='group',
        height=500,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#e0e0e0',
        yaxis_range=[0, 1.12],
        yaxis_title="Score",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # ── Confusion Matrices ──
    st.markdown("### 🔄 Confusion Matrices")
    
    cols = st.columns(len(model_names))
    
    class_names = ['Normal', 'Attack'] if task_key == 'binary' else ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
    
    for col, model_name in zip(cols, model_names):
        m = task_results[model_name]['metrics']
        cm = np.array(m['confusion_matrix'])
        
        # Normalize
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        display = model_name.replace(f'_{task_key}', '').upper()
        
        with col:
            # Custom text showing both percentage and count
            text = [[f"{cm_norm[i][j]:.1%}<br>({cm[i][j]:,})" for j in range(len(class_names))] for i in range(len(class_names))]
            
            fig = go.Figure(data=go.Heatmap(
                z=cm_norm,
                x=class_names,
                y=class_names,
                colorscale='Blues',
                text=text,
                texttemplate='%{text}',
                textfont={"size": 10},
                showscale=False,
            ))
            fig.update_layout(
                title=f"{display}",
                height=350 if task_key == 'binary' else 450,
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#e0e0e0',
                xaxis_title="Predicted",
                yaxis_title="Actual",
                yaxis_autorange='reversed',
            )
            st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # ── Per-Class Performance ──
    st.markdown("### 📋 Per-Class Performance Report")
    
    selected_model = st.selectbox("Select model:", model_names,
                                   format_func=lambda x: x.replace(f'_{task_key}', '').upper())
    
    report = task_results[selected_model]['metrics']['classification_report']
    
    # Convert to DataFrame
    report_df = pd.DataFrame(report).T
    if 'support' in report_df.columns:
        report_df['support'] = report_df['support'].astype(int)
    
    st.dataframe(
        report_df.style.format({
            'precision': '{:.4f}', 'recall': '{:.4f}',
            'f1-score': '{:.4f}', 'support': '{:,.0f}'
        }).background_gradient(cmap='Blues', subset=['precision', 'recall', 'f1-score']),
        use_container_width=True
    )
    
    st.divider()
    
    # ── Training Times ──
    st.markdown("### ⏱️ Training Times")
    
    training_times = metadata.get('training_times', {})
    if training_times:
        time_df = pd.DataFrame([
            {'Model': k.upper(), 'Time (seconds)': round(v, 2)}
            for k, v in training_times.items()
        ])
        
        fig = go.Figure(data=[go.Bar(
            x=time_df['Model'],
            y=time_df['Time (seconds)'],
            marker_color=['#3498db', '#3498db', '#e74c3c', '#e74c3c', '#2ecc71', '#2ecc71'],
            text=time_df['Time (seconds)'].apply(lambda x: f"{x:.1f}s"),
            textposition='outside',
        )])
        fig.update_layout(
            height=400,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font_color='#e0e0e0',
            yaxis_title="Time (seconds)",
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # ── Generated Figures ──
    figures_dir = os.path.join(PROJECT_ROOT, "results", "figures")
    if os.path.exists(figures_dir):
        st.markdown("### 🖼️ Generated Visualizations")
        
        fig_files = [f for f in os.listdir(figures_dir) if f.endswith('.png') and ('confusion' in f or 'metrics' in f or 'roc' in f or 'training' in f)]
        
        if fig_files:
            selected_fig = st.selectbox("Select visualization:", fig_files)
            fig_path = os.path.join(figures_dir, selected_fig)
            st.image(fig_path, use_container_width=True)
