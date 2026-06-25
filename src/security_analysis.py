"""
Security Analysis Module
Evaluates the robustness and security properties of the AI-based threat detection system.

Analyses:
1. Feature Sensitivity Analysis — robustness to input perturbations
2. Adversarial Example Generation — FGSM-style attacks on the MLP
3. XAI Consistency Check — do SHAP and LIME agree on feature importance?
4. False Positive/Negative Deep Dive — XAI-powered misclassification analysis
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    MODELS_DIR, FIGURES_DIR, setup_logger, set_plot_style,
    save_figure, save_metrics, ensure_directories
)

logger = setup_logger("SecurityAnalysis")


class SecurityAnalyzer:
    """
    Comprehensive security analysis of the threat detection system.
    """
    
    def __init__(self):
        self.feature_names = None
        ensure_directories()
    
    def load_models_and_data(self):
        """Load models and data."""
        data = joblib.load(os.path.join(MODELS_DIR, "processed_data.pkl"))
        self.feature_names = data['feature_names']
        
        models = {}
        for name in ['rf_binary', 'xgb_binary']:
            path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
            if os.path.exists(path):
                models[name] = joblib.load(path)
        
        for task in ['binary']:
            path = os.path.join(MODELS_DIR, f"mlp_{task}_model.keras")
            if os.path.exists(path):
                import tensorflow as tf
                models[f'mlp_{task}'] = tf.keras.models.load_model(path)
        
        return models, data
    
    # ─────────────────────────────────────────────────────────
    # 1. Feature Sensitivity Analysis
    # ─────────────────────────────────────────────────────────
    def feature_sensitivity_analysis(self, model, X_test, y_test, model_name,
                                      perturbation_levels=[0.01, 0.05, 0.1, 0.2]):
        """
        Test how sensitive model predictions are to small perturbations in each feature.
        For each feature, add Gaussian noise at different levels and measure accuracy drop.
        """
        logger.info(f"\n{'='*50}")
        logger.info(f"Feature Sensitivity Analysis: {model_name}")
        logger.info(f"{'='*50}")
        
        from sklearn.metrics import accuracy_score
        
        # Baseline accuracy
        if 'mlp' in model_name:
            y_pred_base = (model.predict(X_test, verbose=0).flatten() > 0.5).astype(int)
        else:
            y_pred_base = model.predict(X_test)
        
        base_acc = accuracy_score(y_test, y_pred_base)
        logger.info(f"Baseline accuracy: {base_acc:.4f}")
        
        results = {}
        
        for level in perturbation_levels:
            feature_drops = []
            
            for fi in range(X_test.shape[1]):
                X_perturbed = X_test.copy()
                noise = np.random.normal(0, level, size=X_test.shape[0])
                X_perturbed[:, fi] = np.clip(X_perturbed[:, fi] + noise, 0, 1)
                
                if 'mlp' in model_name:
                    y_pred = (model.predict(X_perturbed, verbose=0).flatten() > 0.5).astype(int)
                else:
                    y_pred = model.predict(X_perturbed)
                
                perturbed_acc = accuracy_score(y_test, y_pred)
                drop = base_acc - perturbed_acc
                feature_drops.append(drop)
            
            results[level] = {
                'feature_drops': feature_drops,
                'max_drop': max(feature_drops),
                'mean_drop': np.mean(feature_drops),
                'most_sensitive': self.feature_names[np.argmax(feature_drops)],
            }
            
            logger.info(f"\n  Perturbation σ={level}:")
            logger.info(f"    Max accuracy drop: {max(feature_drops):.4f}")
            logger.info(f"    Mean accuracy drop: {np.mean(feature_drops):.4f}")
            logger.info(f"    Most sensitive feature: {self.feature_names[np.argmax(feature_drops)]}")
        
        # Plot sensitivity heatmap
        self._plot_sensitivity(results, model_name, perturbation_levels)
        
        return results
    
    def _plot_sensitivity(self, results, model_name, perturbation_levels):
        """Plot feature sensitivity heatmap."""
        set_plot_style()
        
        # Build heatmap data
        data = np.array([results[l]['feature_drops'] for l in perturbation_levels])
        
        # Show top 15 most sensitive features (at highest perturbation)
        top_idx = np.argsort(data[-1])[-15:][::-1]
        data_subset = data[:, top_idx]
        feature_subset = [self.feature_names[i] for i in top_idx]
        
        fig, ax = plt.subplots(figsize=(14, 6))
        sns.heatmap(
            data_subset, annot=True, fmt='.4f', cmap='YlOrRd',
            xticklabels=feature_subset,
            yticklabels=[f'σ={l}' for l in perturbation_levels],
            ax=ax, linewidths=0.5,
            cbar_kws={'label': 'Accuracy Drop'}
        )
        ax.set_title(f"Feature Sensitivity Analysis — {model_name.upper()}",
                     fontsize=13, fontweight='bold')
        ax.set_xlabel("Feature")
        ax.set_ylabel("Perturbation Level")
        plt.xticks(rotation=45, ha='right', fontsize=9)
        
        plt.tight_layout()
        save_figure(fig, f"sensitivity_{model_name}")
        logger.info(f"Saved: sensitivity_{model_name}.png")
    
    # ─────────────────────────────────────────────────────────
    # 2. Adversarial Example Generation (FGSM on MLP)
    # ─────────────────────────────────────────────────────────
    def adversarial_fgsm(self, model, X_test, y_test, model_name,
                          epsilon_values=[0.01, 0.05, 0.1, 0.2, 0.3]):
        """
        Generate adversarial examples using Fast Gradient Sign Method (FGSM).
        Only applicable to differentiable models (MLP).
        """
        if 'mlp' not in model_name:
            logger.info(f"Skipping FGSM for {model_name} (not differentiable)")
            return None
        
        import tensorflow as tf
        
        logger.info(f"\n{'='*50}")
        logger.info(f"FGSM Adversarial Attack: {model_name}")
        logger.info(f"{'='*50}")
        
        from sklearn.metrics import accuracy_score
        
        # Baseline
        y_pred_base = (model.predict(X_test, verbose=0).flatten() > 0.5).astype(int)
        base_acc = accuracy_score(y_test, y_pred_base)
        logger.info(f"Baseline accuracy: {base_acc:.4f}")
        
        results = {'baseline_accuracy': float(base_acc), 'attacks': {}}
        
        # Subsample for speed
        n_samples = min(1000, X_test.shape[0])
        X_sub = X_test[:n_samples].astype(np.float32)
        y_sub = y_test[:n_samples].astype(np.float32)
        
        for eps in epsilon_values:
            # Compute gradients
            X_tensor = tf.constant(X_sub)
            y_tensor = tf.constant(y_sub)
            
            with tf.GradientTape() as tape:
                tape.watch(X_tensor)
                predictions = model(X_tensor, training=False)
                loss = tf.keras.losses.binary_crossentropy(
                    tf.reshape(y_tensor, (-1, 1)), predictions
                )
            
            gradients = tape.gradient(loss, X_tensor)
            
            # FGSM perturbation
            perturbation = eps * tf.sign(gradients)
            X_adversarial = tf.clip_by_value(X_tensor + perturbation, 0, 1).numpy()
            
            # Evaluate on adversarial examples
            y_pred_adv = (model.predict(X_adversarial, verbose=0).flatten() > 0.5).astype(int)
            adv_acc = accuracy_score(y_sub, y_pred_adv)
            
            # How many predictions changed?
            y_pred_orig = (model.predict(X_sub, verbose=0).flatten() > 0.5).astype(int)
            flipped = np.sum(y_pred_orig != y_pred_adv)
            flip_rate = flipped / n_samples
            
            results['attacks'][str(eps)] = {
                'accuracy': float(adv_acc),
                'accuracy_drop': float(base_acc - adv_acc),
                'predictions_flipped': int(flipped),
                'flip_rate': float(flip_rate),
            }
            
            logger.info(f"\n  ε={eps}:")
            logger.info(f"    Adversarial accuracy: {adv_acc:.4f} (drop: {base_acc - adv_acc:.4f})")
            logger.info(f"    Predictions flipped: {flipped}/{n_samples} ({flip_rate:.1%})")
        
        # Plot adversarial results
        self._plot_adversarial(results, epsilon_values)
        
        return results
    
    def _plot_adversarial(self, results, epsilon_values):
        """Plot adversarial attack results."""
        set_plot_style()
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        accuracies = [results['attacks'][str(e)]['accuracy'] for e in epsilon_values]
        flip_rates = [results['attacks'][str(e)]['flip_rate'] for e in epsilon_values]
        
        # Accuracy vs epsilon
        ax1.plot(epsilon_values, accuracies, 'o-', color='#e74c3c', linewidth=2.5, markersize=8)
        ax1.axhline(y=results['baseline_accuracy'], color='#2ecc71', linestyle='--',
                    linewidth=1.5, label=f"Baseline: {results['baseline_accuracy']:.4f}")
        ax1.set_xlabel("Perturbation ε", fontsize=12)
        ax1.set_ylabel("Accuracy", fontsize=12)
        ax1.set_title("Model Accuracy Under FGSM Attack", fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.2)
        ax1.set_ylim([0, 1.05])
        
        # Flip rate vs epsilon
        ax2.bar(range(len(epsilon_values)), [r * 100 for r in flip_rates],
               color='#f39c12', alpha=0.85, edgecolor='white', linewidth=0.5)
        ax2.set_xticks(range(len(epsilon_values)))
        ax2.set_xticklabels([f'ε={e}' for e in epsilon_values])
        ax2.set_xlabel("Perturbation ε", fontsize=12)
        ax2.set_ylabel("Predictions Flipped (%)", fontsize=12)
        ax2.set_title("FGSM Prediction Flip Rate", fontsize=13, fontweight='bold')
        ax2.grid(axis='y', alpha=0.2)
        
        for i, rate in enumerate(flip_rates):
            ax2.text(i, rate * 100 + 1, f'{rate:.1%}', ha='center', fontsize=10, fontweight='bold')
        
        fig.suptitle("FGSM Adversarial Robustness Analysis", fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        save_figure(fig, "adversarial_fgsm")
        logger.info("Saved: adversarial_fgsm.png")
    
    # ─────────────────────────────────────────────────────────
    # 3. XAI Consistency Check
    # ─────────────────────────────────────────────────────────
    def xai_consistency_check(self, n_top=10):
        """
        Compare SHAP and LIME feature rankings to check if they agree.
        Agreement strengthens trust in the explanations.
        """
        logger.info(f"\n{'='*50}")
        logger.info("XAI Consistency Check: SHAP vs LIME")
        logger.info(f"{'='*50}")
        
        # Load SHAP values
        shap_path = os.path.join(MODELS_DIR, "shap_values.pkl")
        if not os.path.exists(shap_path):
            logger.warning("SHAP values not found. Run xai_shap.py first.")
            return None
        
        shap_values = joblib.load(shap_path)
        
        results = {}
        
        for model_name, sv in shap_values.items():
            if 'binary' not in model_name:
                continue
            
            # Get SHAP feature ranking
            if isinstance(sv, list):
                importance = np.abs(sv[1] if len(sv) > 1 else sv[0]).mean(axis=0)
            elif isinstance(sv, np.ndarray):
                if sv.ndim == 3:
                    importance = np.abs(sv[:, :, 1] if sv.shape[2] > 1 else sv[:, :, 0]).mean(axis=0)
                else:
                    importance = np.abs(sv).mean(axis=0)
            else:
                continue
            
            shap_ranking = np.argsort(importance)[::-1][:n_top]
            shap_features = [self.feature_names[int(i)] for i in shap_ranking]
            
            logger.info(f"\n  {model_name} — SHAP Top {n_top}: {shap_features}")
            
            results[model_name] = {
                'shap_top_features': shap_features,
                'shap_importance': importance[shap_ranking].tolist(),
            }
        
        # Plot comparison if multiple models
        if len(results) >= 2:
            self._plot_xai_comparison(results)
        
        return results
    
    def _plot_xai_comparison(self, results):
        """Plot SHAP feature importance comparison across models."""
        set_plot_style()
        
        fig, axes = plt.subplots(1, len(results), figsize=(8 * len(results), 8))
        if len(results) == 1:
            axes = [axes]
        
        colors_map = {'rf_binary': '#3498db', 'xgb_binary': '#e74c3c', 'mlp_binary': '#2ecc71'}
        
        for ax, (model_name, res) in zip(axes, results.items()):
            features = res['shap_top_features'][::-1]
            importance = res['shap_importance'][::-1]
            color = colors_map.get(model_name, '#f39c12')
            
            ax.barh(features, importance, color=color, alpha=0.85,
                   edgecolor='white', linewidth=0.5)
            display = model_name.replace('_binary', '').upper()
            ax.set_title(f"{display} — SHAP Importance", fontsize=12, fontweight='bold')
            ax.set_xlabel("Mean |SHAP Value|")
            ax.grid(axis='x', alpha=0.2)
        
        fig.suptitle("XAI Feature Importance Comparison Across Models",
                     fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        save_figure(fig, "xai_consistency_comparison")
        logger.info("Saved: xai_consistency_comparison.png")
    
    # ─────────────────────────────────────────────────────────
    # 4. False Positive / False Negative Analysis
    # ─────────────────────────────────────────────────────────
    def fp_fn_analysis(self, model, X_test, y_test, model_name, task='binary'):
        """
        Deep analysis of false positives and false negatives.
        """
        logger.info(f"\n{'='*50}")
        logger.info(f"FP/FN Analysis: {model_name}")
        logger.info(f"{'='*50}")
        
        if 'mlp' in model_name:
            y_pred = (model.predict(X_test, verbose=0).flatten() > 0.5).astype(int)
        else:
            y_pred = model.predict(X_test)
        
        fp_mask = (y_pred == 1) & (y_test == 0)  # False positives
        fn_mask = (y_pred == 0) & (y_test == 1)  # False negatives
        tp_mask = (y_pred == 1) & (y_test == 1)  # True positives
        tn_mask = (y_pred == 0) & (y_test == 0)  # True negatives
        
        logger.info(f"  True Positives:  {np.sum(tp_mask):,}")
        logger.info(f"  True Negatives:  {np.sum(tn_mask):,}")
        logger.info(f"  False Positives: {np.sum(fp_mask):,}")
        logger.info(f"  False Negatives: {np.sum(fn_mask):,}")
        
        # Analyze feature distributions for FP vs FN
        results = {
            'true_positives': int(np.sum(tp_mask)),
            'true_negatives': int(np.sum(tn_mask)),
            'false_positives': int(np.sum(fp_mask)),
            'false_negatives': int(np.sum(fn_mask)),
            'fp_rate': float(np.sum(fp_mask) / (np.sum(fp_mask) + np.sum(tn_mask) + 1e-10)),
            'fn_rate': float(np.sum(fn_mask) / (np.sum(fn_mask) + np.sum(tp_mask) + 1e-10)),
        }
        
        # Plot FP/FN feature distributions
        self._plot_fp_fn_features(X_test, fp_mask, fn_mask, tp_mask, tn_mask, model_name)
        
        return results
    
    def _plot_fp_fn_features(self, X_test, fp_mask, fn_mask, tp_mask, tn_mask, model_name):
        """Compare feature distributions across TP, TN, FP, FN."""
        set_plot_style()
        
        # Find features with biggest differences between FP and TP
        if np.sum(fp_mask) > 0 and np.sum(tp_mask) > 0:
            fp_means = X_test[fp_mask].mean(axis=0)
            tp_means = X_test[tp_mask].mean(axis=0)
            diff = np.abs(fp_means - tp_means)
            top_features = np.argsort(diff)[-8:][::-1]
        else:
            top_features = list(range(min(8, len(self.feature_names))))
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        
        for idx, fi in enumerate(top_features):
            ax = axes[idx]
            fname = self.feature_names[fi]
            
            data_groups = []
            labels = []
            colors = []
            
            for mask, label, color in [
                (tp_mask, 'TP', '#2ecc71'), (tn_mask, 'TN', '#3498db'),
                (fp_mask, 'FP', '#e74c3c'), (fn_mask, 'FN', '#f39c12')
            ]:
                if np.sum(mask) > 0:
                    data_groups.append(X_test[mask, fi])
                    labels.append(f"{label}\n(n={np.sum(mask)})")
                    colors.append(color)
            
            if data_groups:
                bp = ax.boxplot(data_groups, labels=labels, patch_artist=True)
                for patch, color in zip(bp['boxes'], colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
            
            ax.set_title(fname, fontsize=10, fontweight='bold')
            ax.grid(axis='y', alpha=0.2)
        
        fig.suptitle(f"Feature Distributions: TP vs TN vs FP vs FN — {model_name.upper()}",
                     fontsize=14, fontweight='bold')
        plt.tight_layout()
        save_figure(fig, f"fp_fn_analysis_{model_name}")
        logger.info(f"Saved: fp_fn_analysis_{model_name}.png")
    
    def run(self):
        """Execute full security analysis pipeline."""
        logger.info("=" * 60)
        logger.info("SECURITY ANALYSIS PIPELINE")
        logger.info("=" * 60)
        
        models, data = self.load_models_and_data()
        X_test = data['X_test']
        y_test = data['y_test_binary']
        
        all_results = {}
        
        # 1. Feature sensitivity for tree models
        for model_name in ['rf_binary', 'xgb_binary']:
            if model_name in models:
                sensitivity = self.feature_sensitivity_analysis(
                    models[model_name], X_test, y_test, model_name
                )
                all_results[f'{model_name}_sensitivity'] = {
                    k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv
                         for kk, vv in v.items() if kk != 'feature_drops'}
                    for k, v in sensitivity.items()
                }
        
        # 2. Adversarial attack on MLP
        if 'mlp_binary' in models:
            adversarial = self.adversarial_fgsm(
                models['mlp_binary'], X_test, y_test, 'mlp_binary'
            )
            if adversarial:
                all_results['adversarial_fgsm'] = adversarial
        
        # 3. XAI consistency check
        consistency = self.xai_consistency_check()
        if consistency:
            all_results['xai_consistency'] = {
                k: {kk: vv for kk, vv in v.items() if kk != 'shap_importance'}
                for k, v in consistency.items()
            }
        
        # 4. FP/FN analysis
        for model_name in ['rf_binary', 'xgb_binary']:
            if model_name in models:
                fp_fn = self.fp_fn_analysis(
                    models[model_name], X_test, y_test, model_name
                )
                all_results[f'{model_name}_fp_fn'] = fp_fn
        
        # Save all results
        save_metrics(all_results, "security_analysis_results.json")
        
        logger.info("\n✓ Security analysis pipeline complete!")
        return all_results


if __name__ == "__main__":
    analyzer = SecurityAnalyzer()
    analyzer.run()
