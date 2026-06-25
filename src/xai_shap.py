"""
SHAP Explainability Module
Generates global and local SHAP explanations for all trained models.

Global Explanations:
- Summary (beeswarm) plot — feature importance across all predictions
- Bar plot — mean |SHAP values| per feature
- Dependence plots — how individual features affect predictions

Local Explanations:
- Waterfall plot — breakdown of a single prediction
- Force plot — visual force diagram for individual instances
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import shap
import joblib
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    MODELS_DIR, FIGURES_DIR, setup_logger, set_plot_style,
    save_figure, save_metrics, ensure_directories
)

logger = setup_logger("XAI_SHAP")


class SHAPExplainer:
    """
    Generate SHAP explanations for all trained models.
    Uses TreeExplainer for RF/XGBoost (exact, fast) and
    KernelExplainer for MLP (model-agnostic, slower).
    """
    
    def __init__(self):
        self.explainers = {}
        self.shap_values = {}
        self.feature_names = None
        ensure_directories()
    
    def load_models_and_data(self):
        """Load models and preprocessed data."""
        data = joblib.load(os.path.join(MODELS_DIR, "processed_data.pkl"))
        self.feature_names = data['feature_names']
        
        models = {}
        
        # Load sklearn/xgboost models
        for name in ['rf_binary', 'xgb_binary', 'rf_multi', 'xgb_multi']:
            path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
            if os.path.exists(path):
                models[name] = joblib.load(path)
                logger.info(f"Loaded: {name}")
        
        # Load MLP models
        for task in ['binary', 'multi']:
            path = os.path.join(MODELS_DIR, f"mlp_{task}_model.keras")
            if os.path.exists(path):
                import tensorflow as tf
                models[f'mlp_{task}'] = tf.keras.models.load_model(path)
                logger.info(f"Loaded: mlp_{task}")
        
        return models, data
    
    def compute_shap_values(self, model, X_test, model_name, n_background=100, n_explain=500):
        """Compute SHAP values for a model."""
        logger.info(f"\nComputing SHAP values for {model_name}...")
        
        # Subsample for efficiency
        if X_test.shape[0] > n_explain:
            np.random.seed(42)
            indices = np.random.choice(X_test.shape[0], n_explain, replace=False)
            X_explain = X_test[indices]
        else:
            X_explain = X_test
        
        if 'rf' in model_name or 'xgb' in model_name:
            # TreeExplainer — fast and exact
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_explain)
        elif 'mlp' in model_name:
            # KernelExplainer — model-agnostic but slower
            bg_indices = np.random.choice(X_test.shape[0], min(n_background, X_test.shape[0]), replace=False)
            background = X_test[bg_indices]
            
            if 'binary' in model_name:
                predict_fn = lambda x: model.predict(x, verbose=0).flatten()
            else:
                predict_fn = lambda x: model.predict(x, verbose=0)
            
            explainer = shap.KernelExplainer(predict_fn, background)
            sv = explainer.shap_values(X_explain[:100])  # Fewer samples for MLP (slower)
            X_explain = X_explain[:100]
        else:
            logger.warning(f"  Unknown model type: {model_name}")
            return None, None, None
        
        self.explainers[model_name] = explainer
        self.shap_values[model_name] = sv
        
        logger.info(f"  SHAP values computed: {type(sv)}")
        if isinstance(sv, list):
            logger.info(f"  Classes: {len(sv)}, Shape per class: {sv[0].shape}")
        elif isinstance(sv, np.ndarray):
            logger.info(f"  Shape: {sv.shape}")
        
        return sv, X_explain, explainer
    
    def plot_summary(self, sv, X_explain, model_name, task='binary'):
        """Generate SHAP summary (beeswarm) plot."""
        logger.info(f"  Generating summary plot for {model_name}...")
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        if isinstance(sv, list):
            # Multi-class: use class 1 (attack) for binary, or combine for multi
            if task == 'binary' and len(sv) == 2:
                plot_sv = sv[1]
            else:
                plot_sv = sv
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            if task == 'binary' and sv.shape[2] == 2:
                plot_sv = sv[:, :, 1]
            else:
                plot_sv = [sv[:, :, i] for i in range(sv.shape[2])]
        else:
            plot_sv = sv
        
        plt.sca(ax)
        shap.summary_plot(
            plot_sv,
            X_explain,
            feature_names=self.feature_names,
            show=False,
            max_display=20,
            plot_size=None,
        )
        
        ax.set_title(f"SHAP Feature Importance — {model_name.replace('_', ' ').upper()}",
                     fontsize=13, fontweight='bold', pad=15)
        
        plt.tight_layout()
        save_figure(fig, f"shap_summary_{model_name}")
        logger.info(f"  Saved: shap_summary_{model_name}.png")
    
    def plot_bar(self, sv, X_explain, model_name, task='binary'):
        """Generate SHAP bar plot (mean |SHAP values|)."""
        logger.info(f"  Generating bar plot for {model_name}...")
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if isinstance(sv, list):
            if task == 'binary' and len(sv) == 2:
                mean_abs = np.abs(sv[1]).mean(axis=0)
            else:
                # Average across all classes
                mean_abs = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            if task == 'binary' and sv.shape[2] == 2:
                mean_abs = np.abs(sv[:, :, 1]).mean(axis=0)
            else:
                mean_abs = np.abs(sv).mean(axis=(0, 2))
        else:
            mean_abs = np.abs(sv).mean(axis=0)
        
        # Sort and plot top 20
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': mean_abs
        }).sort_values('importance', ascending=True).tail(20)
        
        colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, 20))
        ax.barh(feature_importance['feature'], feature_importance['importance'],
               color=colors, edgecolor='white', linewidth=0.5)
        ax.set_xlabel("Mean |SHAP Value|", fontsize=12)
        ax.set_title(f"SHAP Feature Importance — {model_name.replace('_', ' ').upper()}",
                     fontsize=13, fontweight='bold')
        ax.grid(axis='x', alpha=0.2)
        
        plt.tight_layout()
        save_figure(fig, f"shap_bar_{model_name}")
        logger.info(f"  Saved: shap_bar_{model_name}.png")
    
    def plot_waterfall(self, sv, X_explain, model_name, sample_idx=0, task='binary'):
        """Generate SHAP waterfall plot for a single prediction."""
        logger.info(f"  Generating waterfall plot for {model_name}, sample {sample_idx}...")
        
        try:
            if isinstance(sv, list):
                if task == 'binary' and len(sv) == 2:
                    values = sv[1][sample_idx]
                    base = self.explainers[model_name].expected_value
                    if isinstance(base, (list, np.ndarray)):
                        base = base[1]
                else:
                    values = sv[1][sample_idx] if len(sv) > 1 else sv[0][sample_idx]
                    base = self.explainers[model_name].expected_value
                    if isinstance(base, (list, np.ndarray)):
                        base = base[1] if len(base) > 1 else base[0]
            elif isinstance(sv, np.ndarray) and sv.ndim == 3:
                if task == 'binary' and sv.shape[2] == 2:
                    values = sv[sample_idx, :, 1]
                    base = self.explainers[model_name].expected_value
                    if isinstance(base, (list, np.ndarray)):
                        base = base[1]
                else:
                    values = sv[sample_idx, :, 0]
                    base = self.explainers[model_name].expected_value
                    if isinstance(base, (list, np.ndarray)):
                        base = base[0]
            else:
                values = sv[sample_idx]
                base = self.explainers[model_name].expected_value
                if isinstance(base, (list, np.ndarray)):
                    base = base[0] if len(base) > 0 else 0
            
            explanation = shap.Explanation(
                values=values,
                base_values=float(base),
                data=X_explain[sample_idx],
                feature_names=self.feature_names
            )
            
            fig, ax = plt.subplots(figsize=(10, 8))
            plt.sca(ax)
            shap.plots.waterfall(explanation, show=False, max_display=15)
            ax.set_title(f"SHAP Waterfall — {model_name.upper()} (Sample {sample_idx})",
                        fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            save_figure(fig, f"shap_waterfall_{model_name}_sample{sample_idx}")
            logger.info(f"  Saved: shap_waterfall_{model_name}_sample{sample_idx}.png")
        except Exception as e:
            logger.warning(f"  Waterfall plot failed: {e}")
    
    def plot_dependence(self, sv, X_explain, model_name, feature_idx=0, task='binary'):
        """Generate SHAP dependence plot for a specific feature."""
        logger.info(f"  Generating dependence plot for {model_name}, feature {feature_idx}...")
        
        try:
            if isinstance(sv, list):
                if task == 'binary' and len(sv) == 2:
                    plot_sv = sv[1]
                else:
                    plot_sv = sv[0]
            elif isinstance(sv, np.ndarray) and sv.ndim == 3:
                if task == 'binary' and sv.shape[2] == 2:
                    plot_sv = sv[:, :, 1]
                else:
                    plot_sv = sv[:, :, 0]
            else:
                plot_sv = sv
            
            fig, ax = plt.subplots(figsize=(10, 6))
            plt.sca(ax)
            shap.dependence_plot(
                feature_idx, plot_sv, X_explain,
                feature_names=self.feature_names,
                show=False, ax=ax
            )
            ax.set_title(f"SHAP Dependence — {self.feature_names[feature_idx]} ({model_name.upper()})",
                        fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            save_figure(fig, f"shap_dependence_{model_name}_{self.feature_names[feature_idx]}")
        except Exception as e:
            logger.warning(f"  Dependence plot failed: {e}")
    
    def save_shap_data(self):
        """Save SHAP values for dashboard use."""
        save_data = {}
        for model_name, sv in self.shap_values.items():
            if isinstance(sv, list):
                save_data[model_name] = [s.tolist() if isinstance(s, np.ndarray) else s for s in sv]
            elif isinstance(sv, np.ndarray):
                save_data[model_name] = sv.tolist()
        
        # Save as joblib (more efficient for large arrays)
        save_path = os.path.join(MODELS_DIR, "shap_values.pkl")
        joblib.dump(self.shap_values, save_path)
        logger.info(f"SHAP values saved to {save_path}")
    
    def run(self):
        """Execute full SHAP explanation pipeline."""
        logger.info("=" * 60)
        logger.info("SHAP EXPLANATION PIPELINE")
        logger.info("=" * 60)
        
        models, data = self.load_models_and_data()
        X_test = data['X_test']
        
        # Process each model (focus on binary task for primary analysis)
        for model_name in ['rf_binary', 'xgb_binary']:
            if model_name not in models:
                continue
            
            task = 'binary' if 'binary' in model_name else 'multi'
            model = models[model_name]
            
            sv, X_explain, explainer = self.compute_shap_values(model, X_test, model_name)
            
            if sv is not None:
                self.plot_summary(sv, X_explain, model_name, task)
                self.plot_bar(sv, X_explain, model_name, task)
                self.plot_waterfall(sv, X_explain, model_name, sample_idx=0, task=task)
                self.plot_waterfall(sv, X_explain, model_name, sample_idx=10, task=task)
                
                # Dependence plots for top 3 features
                if isinstance(sv, list):
                    importance = np.abs(sv[1] if len(sv) > 1 else sv[0]).mean(axis=0)
                elif isinstance(sv, np.ndarray) and sv.ndim == 3:
                    importance = np.abs(sv[:, :, 1] if sv.shape[2] > 1 else sv[:, :, 0]).mean(axis=0)
                else:
                    importance = np.abs(sv).mean(axis=0)
                top_features = np.argsort(importance)[-3:][::-1]
                for fi in top_features:
                    self.plot_dependence(sv, X_explain, model_name, fi, task)
        
        # Also do MLP if available (with smaller sample)
        if 'mlp_binary' in models:
            sv, X_explain, explainer = self.compute_shap_values(
                models['mlp_binary'], X_test, 'mlp_binary', n_background=50, n_explain=100
            )
            if sv is not None:
                self.plot_bar(sv, X_explain, 'mlp_binary', 'binary')
        
        # Save SHAP data
        self.save_shap_data()
        
        logger.info("\n✓ SHAP explanation pipeline complete!")


if __name__ == "__main__":
    explainer = SHAPExplainer()
    explainer.run()
