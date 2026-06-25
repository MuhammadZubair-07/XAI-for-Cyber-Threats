"""
LIME Explainability Module
Generates local, interpretable explanations for individual predictions
using LIME (Local Interpretable Model-agnostic Explanations).
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lime import lime_tabular
import joblib
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    MODELS_DIR, FIGURES_DIR, setup_logger, set_plot_style,
    save_figure, save_metrics, ensure_directories
)

logger = setup_logger("XAI_LIME")

BINARY_NAMES = ['Normal', 'Attack']
MULTI_NAMES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']


class LIMEExplainer:
    """
    Generate LIME explanations for individual predictions.
    LIME creates a local, interpretable surrogate model around each prediction.
    """
    
    def __init__(self):
        self.explainer = None
        self.feature_names = None
        ensure_directories()
    
    def load_models_and_data(self):
        """Load models and preprocessed data."""
        data = joblib.load(os.path.join(MODELS_DIR, "processed_data.pkl"))
        self.feature_names = data['feature_names']
        
        models = {}
        for name in ['rf_binary', 'xgb_binary', 'rf_multi', 'xgb_multi']:
            path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
            if os.path.exists(path):
                models[name] = joblib.load(path)
        
        for task in ['binary', 'multi']:
            path = os.path.join(MODELS_DIR, f"mlp_{task}_model.keras")
            if os.path.exists(path):
                import tensorflow as tf
                models[f'mlp_{task}'] = tf.keras.models.load_model(path)
        
        return models, data
    
    def create_explainer(self, X_train, task='binary'):
        """Create a LIME tabular explainer."""
        class_names = BINARY_NAMES if task == 'binary' else MULTI_NAMES
        
        self.explainer = lime_tabular.LimeTabularExplainer(
            training_data=X_train,
            feature_names=self.feature_names,
            class_names=class_names,
            mode='classification',
            discretize_continuous=True,
            random_state=42,
        )
        
        logger.info(f"LIME explainer created for {task} classification")
        logger.info(f"  Features: {len(self.feature_names)}")
        logger.info(f"  Classes:  {class_names}")
        
        return self.explainer
    
    def explain_instance(self, model, instance, model_name, task='binary', num_features=10):
        """Generate LIME explanation for a single instance."""
        
        if 'mlp' in model_name:
            if task == 'binary':
                def predict_fn(x):
                    preds = model.predict(x, verbose=0).flatten()
                    return np.column_stack([1 - preds, preds])
            else:
                def predict_fn(x):
                    return model.predict(x, verbose=0)
        else:
            predict_fn = model.predict_proba
        
        explanation = self.explainer.explain_instance(
            instance,
            predict_fn,
            num_features=num_features,
            num_samples=1000,
        )
        
        return explanation
    
    def plot_lime_explanation(self, explanation, model_name, sample_idx, task='binary'):
        """Plot LIME explanation as a horizontal bar chart."""
        set_plot_style()
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [2, 1]})
        
        # --- Left: Feature contributions ---
        ax = axes[0]
        features_weights = explanation.as_list()
        features = [fw[0] for fw in features_weights]
        weights = [fw[1] for fw in features_weights]
        
        colors = ['#2ecc71' if w > 0 else '#e74c3c' for w in weights]
        
        y_pos = range(len(features))
        ax.barh(y_pos, weights, color=colors, alpha=0.85, edgecolor='white', linewidth=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(features, fontsize=9)
        ax.set_xlabel("Feature Contribution", fontsize=11)
        ax.set_title(f"LIME Explanation — {model_name.upper()} (Sample {sample_idx})",
                     fontsize=12, fontweight='bold')
        ax.axvline(x=0, color='white', linewidth=0.5, alpha=0.5)
        ax.grid(axis='x', alpha=0.2)
        
        # Add legend
        from matplotlib.patches import Patch
        class_names = BINARY_NAMES if task == 'binary' else MULTI_NAMES
        legend_elements = [
            Patch(facecolor='#2ecc71', label=f'Supports: {class_names[-1]}'),
            Patch(facecolor='#e74c3c', label=f'Supports: {class_names[0]}'),
        ]
        ax.legend(handles=legend_elements, loc='lower right', fontsize=9, framealpha=0.8)
        
        # --- Right: Prediction probabilities ---
        ax2 = axes[1]
        probs = explanation.predict_proba
        bar_colors = ['#3498db', '#e74c3c', '#f39c12', '#9b59b6', '#e67e22']
        
        bars = ax2.barh(range(len(probs)), probs,
                       color=bar_colors[:len(probs)], alpha=0.85,
                       edgecolor='white', linewidth=0.5)
        ax2.set_yticks(range(len(probs)))
        ax2.set_yticklabels(class_names[:len(probs)], fontsize=10)
        ax2.set_xlabel("Probability", fontsize=11)
        ax2.set_title("Prediction Probabilities", fontsize=12, fontweight='bold')
        ax2.set_xlim([0, 1.1])
        
        for bar, prob in zip(bars, probs):
            ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                    f'{prob:.3f}', va='center', fontsize=10, fontweight='bold')
        
        ax2.grid(axis='x', alpha=0.2)
        
        plt.tight_layout()
        save_figure(fig, f"lime_explanation_{model_name}_sample{sample_idx}")
        logger.info(f"  Saved: lime_explanation_{model_name}_sample{sample_idx}.png")
        
        return fig
    
    def compare_explanations(self, models, X_test, y_test, sample_idx, task='binary'):
        """Compare LIME explanations across different models for the same sample."""
        set_plot_style()
        
        model_names = [k for k in models if task in k]
        n_models = len(model_names)
        
        if n_models == 0:
            return
        
        fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 7))
        if n_models == 1:
            axes = [axes]
        
        instance = X_test[sample_idx]
        true_label = y_test[sample_idx]
        class_names = BINARY_NAMES if task == 'binary' else MULTI_NAMES
        
        for ax, model_name in zip(axes, model_names):
            explanation = self.explain_instance(models[model_name], instance, model_name, task)
            
            features_weights = explanation.as_list()
            features = [fw[0] for fw in features_weights]
            weights = [fw[1] for fw in features_weights]
            
            colors = ['#2ecc71' if w > 0 else '#e74c3c' for w in weights]
            
            ax.barh(range(len(features)), weights, color=colors, alpha=0.85,
                   edgecolor='white', linewidth=0.5)
            ax.set_yticks(range(len(features)))
            ax.set_yticklabels(features, fontsize=8)
            ax.set_xlabel("Contribution")
            
            pred_class = class_names[np.argmax(explanation.predict_proba)]
            display = model_name.replace(f'_{task}', '').upper()
            ax.set_title(f"{display}\nPredicted: {pred_class}", fontsize=11, fontweight='bold')
            ax.axvline(x=0, color='white', linewidth=0.5, alpha=0.5)
            ax.grid(axis='x', alpha=0.2)
        
        true_class = class_names[int(true_label)]
        fig.suptitle(f"LIME Comparison — Sample {sample_idx} (True: {true_class})",
                    fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        save_figure(fig, f"lime_comparison_sample{sample_idx}_{task}")
        logger.info(f"Saved: lime_comparison_sample{sample_idx}_{task}.png")
    
    def analyze_misclassified(self, model, X_test, y_test, y_pred, model_name, task='binary', n_samples=3):
        """Analyze misclassified samples with LIME to understand why the model failed."""
        logger.info(f"\nAnalyzing misclassified samples for {model_name}...")
        
        misclassified = np.where(y_test != y_pred)[0]
        
        if len(misclassified) == 0:
            logger.info("  No misclassified samples found!")
            return
        
        logger.info(f"  Total misclassified: {len(misclassified)}")
        
        # Take a random sample of misclassified instances
        np.random.seed(42)
        sample_indices = np.random.choice(misclassified, min(n_samples, len(misclassified)), replace=False)
        
        class_names = BINARY_NAMES if task == 'binary' else MULTI_NAMES
        
        for idx in sample_indices:
            explanation = self.explain_instance(model, X_test[idx], model_name, task)
            self.plot_lime_explanation(explanation, f"{model_name}_misclassified", idx, task)
            
            true_label = class_names[int(y_test[idx])]
            pred_label = class_names[int(y_pred[idx])]
            logger.info(f"  Sample {idx}: True={true_label}, Predicted={pred_label}")
    
    def compute_explanation_fidelity(self, model, X_test, model_name, task='binary', n_samples=50):
        """Measure how faithful LIME explanations are to the original model."""
        logger.info(f"\nComputing LIME explanation fidelity for {model_name}...")
        
        np.random.seed(42)
        indices = np.random.choice(X_test.shape[0], min(n_samples, X_test.shape[0]), replace=False)
        
        scores = []
        for idx in indices:
            explanation = self.explain_instance(model, X_test[idx], model_name, task)
            scores.append(explanation.score)
        
        avg_fidelity = np.mean(scores)
        std_fidelity = np.std(scores)
        
        logger.info(f"  Average Fidelity (R²): {avg_fidelity:.4f} ± {std_fidelity:.4f}")
        
        return {'mean_fidelity': float(avg_fidelity), 'std_fidelity': float(std_fidelity)}
    
    def run(self):
        """Execute full LIME explanation pipeline."""
        logger.info("=" * 60)
        logger.info("LIME EXPLANATION PIPELINE")
        logger.info("=" * 60)
        
        models, data = self.load_models_and_data()
        X_train, X_test = data['X_train'], data['X_test']
        
        # Create explainer (using training data statistics)
        self.create_explainer(X_train, task='binary')
        
        fidelity_results = {}
        
        # Generate explanations for key models
        for model_name in ['rf_binary', 'xgb_binary']:
            if model_name not in models:
                continue
            
            model = models[model_name]
            task = 'binary'
            
            logger.info(f"\n{'='*40}")
            logger.info(f"Explaining: {model_name}")
            logger.info(f"{'='*40}")
            
            # Explain several representative samples
            for sample_idx in [0, 5, 15, 30]:
                if sample_idx < X_test.shape[0]:
                    explanation = self.explain_instance(model, X_test[sample_idx], model_name, task)
                    self.plot_lime_explanation(explanation, model_name, sample_idx, task)
            
            # Fidelity analysis
            fidelity = self.compute_explanation_fidelity(model, X_test, model_name, task)
            fidelity_results[model_name] = fidelity
            
            # Analyze misclassified samples
            y_pred = model.predict(X_test)
            self.analyze_misclassified(
                model, X_test, data['y_test_binary'], y_pred, model_name, task
            )
        
        # Cross-model comparison
        if len([k for k in models if 'binary' in k]) >= 2:
            logger.info("\nGenerating cross-model comparison...")
            self.compare_explanations(models, X_test, data['y_test_binary'], sample_idx=0, task='binary')
            self.compare_explanations(models, X_test, data['y_test_binary'], sample_idx=10, task='binary')
        
        # Save fidelity results
        save_metrics(fidelity_results, "lime_fidelity.json")
        
        logger.info("\n✓ LIME explanation pipeline complete!")


if __name__ == "__main__":
    explainer = LIMEExplainer()
    explainer.run()
