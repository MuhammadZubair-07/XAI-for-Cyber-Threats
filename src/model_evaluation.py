"""
Model Evaluation Module
Evaluates trained models using comprehensive metrics and generates visualizations.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score, roc_auc_score
)
import joblib
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    MODELS_DIR, FIGURES_DIR, setup_logger, set_plot_style,
    save_figure, save_metrics, ensure_directories, COLORS
)

logger = setup_logger("ModelEvaluation")

CATEGORY_NAMES = ['Normal', 'DoS', 'Probe', 'R2L', 'U2R']
BINARY_NAMES = ['Normal', 'Attack']


class ModelEvaluator:
    """
    Comprehensive model evaluation with metrics and visualizations.
    """
    
    def __init__(self):
        self.results = {}
        ensure_directories()
    
    def load_models_and_data(self):
        """Load all trained models and test data."""
        # Load data
        data = joblib.load(os.path.join(MODELS_DIR, "processed_data.pkl"))
        
        # Load models
        models = {}
        model_files = {
            'rf_binary': 'rf_binary_model.pkl',
            'rf_multi': 'rf_multi_model.pkl',
            'xgb_binary': 'xgb_binary_model.pkl',
            'xgb_multi': 'xgb_multi_model.pkl',
        }
        
        for name, filename in model_files.items():
            path = os.path.join(MODELS_DIR, filename)
            if os.path.exists(path):
                models[name] = joblib.load(path)
                logger.info(f"Loaded: {name}")
        
        # Load MLP models
        for task in ['binary', 'multi']:
            mlp_path = os.path.join(MODELS_DIR, f"mlp_{task}_model.keras")
            if os.path.exists(mlp_path):
                import tensorflow as tf
                models[f'mlp_{task}'] = tf.keras.models.load_model(mlp_path)
                logger.info(f"Loaded: mlp_{task}")
        
        return models, data
    
    def evaluate_model(self, model, X_test, y_test, model_name, task='binary'):
        """Evaluate a single model and return metrics."""
        logger.info(f"\nEvaluating {model_name} ({task})...")
        
        # Get predictions
        if 'mlp' in model_name:
            y_pred_proba = model.predict(X_test, verbose=0)
            if task == 'binary':
                y_pred_proba = y_pred_proba.flatten()
                y_pred = (y_pred_proba > 0.5).astype(int)
            else:
                y_pred = np.argmax(y_pred_proba, axis=1)
        else:
            y_pred = model.predict(X_test)
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)
            else:
                y_pred_proba = None
        
        # Compute metrics
        target_names = BINARY_NAMES if task == 'binary' else CATEGORY_NAMES
        
        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision_macro': float(precision_score(y_test, y_pred, average='macro', zero_division=0)),
            'recall_macro': float(recall_score(y_test, y_pred, average='macro', zero_division=0)),
            'f1_macro': float(f1_score(y_test, y_pred, average='macro', zero_division=0)),
            'precision_weighted': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
            'recall_weighted': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
            'f1_weighted': float(f1_score(y_test, y_pred, average='weighted', zero_division=0)),
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'classification_report': classification_report(y_test, y_pred, target_names=target_names, zero_division=0, output_dict=True),
        }
        
        # ROC AUC (binary only or one-vs-rest)
        if y_pred_proba is not None:
            try:
                if task == 'binary':
                    if isinstance(y_pred_proba, np.ndarray) and y_pred_proba.ndim == 2:
                        metrics['roc_auc'] = float(roc_auc_score(y_test, y_pred_proba[:, 1]))
                    else:
                        metrics['roc_auc'] = float(roc_auc_score(y_test, y_pred_proba))
                else:
                    metrics['roc_auc'] = float(roc_auc_score(
                        y_test, y_pred_proba, multi_class='ovr', average='weighted'
                    ))
            except Exception as e:
                logger.warning(f"  Could not compute ROC AUC: {e}")
                metrics['roc_auc'] = None
        
        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  F1 Macro:  {metrics['f1_macro']:.4f}")
        logger.info(f"  F1 Weight: {metrics['f1_weighted']:.4f}")
        if metrics.get('roc_auc'):
            logger.info(f"  ROC AUC:   {metrics['roc_auc']:.4f}")
        
        return metrics, y_pred, y_pred_proba
    
    def plot_confusion_matrices(self, results: dict, task='binary'):
        """Plot confusion matrices for all models side by side."""
        set_plot_style()
        target_names = BINARY_NAMES if task == 'binary' else CATEGORY_NAMES
        
        model_names = [k for k in results if task in k]
        n_models = len(model_names)
        if n_models == 0:
            return
        
        fig, axes = plt.subplots(1, n_models, figsize=(7 * n_models, 6))
        if n_models == 1:
            axes = [axes]
        
        colors_list = ['#3498db', '#e74c3c', '#2ecc71']
        
        for idx, (model_name, ax) in enumerate(zip(model_names, axes)):
            cm = np.array(results[model_name]['metrics']['confusion_matrix'])
            
            # Normalize
            cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            
            sns.heatmap(
                cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names,
                ax=ax, linewidths=0.5, square=True,
                cbar_kws={'shrink': 0.8}
            )
            
            # Add raw counts as secondary annotation
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j + 0.5, i + 0.75, f"({cm[i, j]:,})",
                           ha='center', va='center', fontsize=7, color='gray')
            
            display_name = model_name.replace('_binary', '').replace('_multi', '').upper()
            ax.set_title(f"{display_name}", fontsize=13, fontweight='bold', pad=10)
            ax.set_ylabel("True Label" if idx == 0 else "")
            ax.set_xlabel("Predicted Label")
        
        fig.suptitle(f"Confusion Matrices — {task.title()} Classification",
                     fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        save_figure(fig, f"confusion_matrices_{task}")
        logger.info(f"Saved: confusion_matrices_{task}.png")
    
    def plot_roc_curves(self, results: dict, task='binary'):
        """Plot ROC curves for binary classification."""
        if task != 'binary':
            return
        
        set_plot_style()
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
        model_names = [k for k in results if 'binary' in k]
        
        for idx, model_name in enumerate(model_names):
            y_test = results[model_name]['y_test']
            y_proba = results[model_name]['y_pred_proba']
            
            if y_proba is None:
                continue
            
            if isinstance(y_proba, np.ndarray) and y_proba.ndim == 2:
                y_score = y_proba[:, 1]
            else:
                y_score = y_proba
            
            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)
            
            display_name = model_name.replace('_binary', '').upper()
            ax.plot(fpr, tpr, color=colors[idx % len(colors)], linewidth=2.5,
                   label=f"{display_name} (AUC = {roc_auc:.4f})")
        
        # Diagonal reference
        ax.plot([0, 1], [0, 1], 'w--', alpha=0.3, linewidth=1)
        
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.set_title("ROC Curves — Binary Classification", fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11, fancybox=True, framealpha=0.8)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        ax.grid(True, alpha=0.2)
        
        plt.tight_layout()
        save_figure(fig, "roc_curves_binary")
        logger.info("Saved: roc_curves_binary.png")
    
    def plot_metrics_comparison(self, results: dict, task='binary'):
        """Plot bar chart comparing all models' metrics."""
        set_plot_style()
        
        model_names = [k for k in results if task in k]
        metrics_to_plot = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        data = []
        for model_name in model_names:
            display_name = model_name.replace(f'_{task}', '').upper()
            for metric, label in zip(metrics_to_plot, metric_labels):
                data.append({
                    'Model': display_name,
                    'Metric': label,
                    'Value': results[model_name]['metrics'][metric]
                })
        
        df = pd.DataFrame(data)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
        
        x = np.arange(len(metric_labels))
        width = 0.22
        
        for i, model_name in enumerate(model_names):
            display_name = model_name.replace(f'_{task}', '').upper()
            model_data = df[df['Model'] == display_name]
            values = model_data['Value'].values
            
            bars = ax.bar(x + i * width, values, width, label=display_name,
                         color=colors[i % len(colors)], alpha=0.85,
                         edgecolor='white', linewidth=0.5)
            
            # Add value labels
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        ax.set_xlabel("Metric", fontsize=12)
        ax.set_ylabel("Score", fontsize=12)
        ax.set_title(f"Model Performance Comparison — {task.title()} Classification",
                     fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * (len(model_names) - 1) / 2)
        ax.set_xticklabels(metric_labels, fontsize=11)
        ax.legend(fontsize=11, loc='lower right', fancybox=True)
        ax.set_ylim([0, 1.12])
        ax.grid(axis='y', alpha=0.2)
        
        plt.tight_layout()
        save_figure(fig, f"metrics_comparison_{task}")
        logger.info(f"Saved: metrics_comparison_{task}.png")
    
    def plot_training_history(self):
        """Plot MLP training history (loss and accuracy curves)."""
        history_path = os.path.join(MODELS_DIR, "mlp_histories.pkl")
        if not os.path.exists(history_path):
            return
        
        set_plot_style()
        histories = joblib.load(history_path)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        for idx, (task_name, history) in enumerate(histories.items()):
            # Loss
            ax_loss = axes[0][idx]
            ax_loss.plot(history['loss'], label='Train Loss', color='#e74c3c', linewidth=2)
            ax_loss.plot(history['val_loss'], label='Val Loss', color='#3498db', linewidth=2, linestyle='--')
            ax_loss.set_title(f"MLP Loss — {task_name.replace('mlp_', '').title()}", fontweight='bold')
            ax_loss.set_xlabel("Epoch")
            ax_loss.set_ylabel("Loss")
            ax_loss.legend(framealpha=0.8)
            ax_loss.grid(True, alpha=0.2)
            
            # Accuracy
            ax_acc = axes[1][idx]
            ax_acc.plot(history['accuracy'], label='Train Acc', color='#2ecc71', linewidth=2)
            ax_acc.plot(history['val_accuracy'], label='Val Acc', color='#f39c12', linewidth=2, linestyle='--')
            ax_acc.set_title(f"MLP Accuracy — {task_name.replace('mlp_', '').title()}", fontweight='bold')
            ax_acc.set_xlabel("Epoch")
            ax_acc.set_ylabel("Accuracy")
            ax_acc.legend(framealpha=0.8)
            ax_acc.grid(True, alpha=0.2)
        
        fig.suptitle("MLP Training History", fontsize=15, fontweight='bold')
        plt.tight_layout()
        save_figure(fig, "mlp_training_history")
        logger.info("Saved: mlp_training_history.png")
    
    def generate_summary_table(self, results: dict) -> pd.DataFrame:
        """Generate a summary table of all results."""
        rows = []
        for model_name, res in results.items():
            m = res['metrics']
            task = 'Binary' if 'binary' in model_name else 'Multi-class'
            display = model_name.replace('_binary', '').replace('_multi', '').upper()
            
            rows.append({
                'Model': display,
                'Task': task,
                'Accuracy': f"{m['accuracy']:.4f}",
                'Precision': f"{m['precision_weighted']:.4f}",
                'Recall': f"{m['recall_weighted']:.4f}",
                'F1-Score': f"{m['f1_weighted']:.4f}",
                'ROC AUC': f"{m.get('roc_auc', 'N/A')}" if m.get('roc_auc') else 'N/A',
            })
        
        summary = pd.DataFrame(rows)
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 80)
        logger.info("\n" + summary.to_string(index=False))
        
        # Save summary
        summary.to_csv(os.path.join(FIGURES_DIR, "evaluation_summary.csv"), index=False)
        return summary
    
    def run(self):
        """Execute the full evaluation pipeline."""
        logger.info("=" * 60)
        logger.info("MODEL EVALUATION PIPELINE")
        logger.info("=" * 60)
        
        models, data = self.load_models_and_data()
        
        results = {}
        
        for model_name, model in models.items():
            task = 'binary' if 'binary' in model_name else 'multi'
            y_test = data[f'y_test_{task}']
            
            metrics, y_pred, y_pred_proba = self.evaluate_model(
                model, data['X_test'], y_test, model_name, task
            )
            
            results[model_name] = {
                'metrics': metrics,
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba,
                'y_test': y_test,
            }
        
        # Generate visualizations
        for task in ['binary', 'multi']:
            self.plot_confusion_matrices(results, task)
            self.plot_metrics_comparison(results, task)
        
        self.plot_roc_curves(results, 'binary')
        self.plot_training_history()
        
        # Summary table
        summary = self.generate_summary_table(results)
        
        # Save all results
        save_results = {k: {'metrics': v['metrics']} for k, v in results.items()}
        save_metrics(save_results, "evaluation_results.json")
        
        logger.info("\n✓ Evaluation complete!")
        return results


if __name__ == "__main__":
    evaluator = ModelEvaluator()
    evaluator.run()
