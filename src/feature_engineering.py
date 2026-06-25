"""
Feature Engineering Module
Performs feature selection and analysis for the NSL-KDD dataset.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif, SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    FIGURES_DIR, setup_logger, set_plot_style, save_figure,
    ensure_directories, save_metrics, COLORS
)

logger = setup_logger("FeatureEngineering")


class FeatureAnalyzer:
    """
    Analyzes and ranks features using multiple methods:
    1. Mutual Information
    2. ANOVA F-test
    3. Random Forest feature importance
    4. Correlation analysis
    """
    
    def __init__(self, feature_names: list):
        self.feature_names = feature_names
        self.importance_scores = {}
    
    def mutual_information_ranking(self, X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
        """Rank features by mutual information with the target."""
        logger.info("Computing Mutual Information scores...")
        mi_scores = mutual_info_classif(X, y, random_state=42)
        
        ranking = pd.DataFrame({
            'feature': self.feature_names,
            'mi_score': mi_scores
        }).sort_values('mi_score', ascending=False).reset_index(drop=True)
        
        self.importance_scores['mutual_information'] = ranking
        logger.info(f"  Top 5: {ranking.head()['feature'].tolist()}")
        return ranking
    
    def anova_ranking(self, X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
        """Rank features using ANOVA F-test."""
        logger.info("Computing ANOVA F-test scores...")
        selector = SelectKBest(f_classif, k='all')
        selector.fit(X, y)
        
        ranking = pd.DataFrame({
            'feature': self.feature_names,
            'f_score': selector.scores_,
            'p_value': selector.pvalues_
        }).sort_values('f_score', ascending=False).reset_index(drop=True)
        
        self.importance_scores['anova'] = ranking
        logger.info(f"  Top 5: {ranking.head()['feature'].tolist()}")
        return ranking
    
    def random_forest_ranking(self, X: np.ndarray, y: np.ndarray) -> pd.DataFrame:
        """Rank features using a quick Random Forest."""
        logger.info("Computing Random Forest feature importances...")
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        
        ranking = pd.DataFrame({
            'feature': self.feature_names,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False).reset_index(drop=True)
        
        self.importance_scores['random_forest'] = ranking
        logger.info(f"  Top 5: {ranking.head()['feature'].tolist()}")
        return ranking
    
    def correlation_analysis(self, X: np.ndarray) -> pd.DataFrame:
        """Compute feature correlation matrix."""
        logger.info("Computing feature correlations...")
        df = pd.DataFrame(X, columns=self.feature_names)
        corr_matrix = df.corr()
        
        # Find highly correlated pairs
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i + 1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > 0.9:
                    high_corr_pairs.append({
                        'feature_1': corr_matrix.columns[i],
                        'feature_2': corr_matrix.columns[j],
                        'correlation': corr_matrix.iloc[i, j]
                    })
        
        if high_corr_pairs:
            logger.info(f"  Found {len(high_corr_pairs)} highly correlated pairs (|r| > 0.9)")
        
        return corr_matrix
    
    def plot_feature_importance(self, top_n: int = 20):
        """Plot combined feature importance from all methods."""
        set_plot_style()
        ensure_directories()
        
        fig, axes = plt.subplots(1, 3, figsize=(20, 8))
        fig.suptitle("Feature Importance Analysis", fontsize=16, fontweight='bold', color='white')
        
        methods = [
            ('mutual_information', 'mi_score', 'Mutual Information', '#3498db'),
            ('anova', 'f_score', 'ANOVA F-Score', '#e74c3c'),
            ('random_forest', 'importance', 'Random Forest', '#2ecc71'),
        ]
        
        for ax, (method, score_col, title, color) in zip(axes, methods):
            if method in self.importance_scores:
                data = self.importance_scores[method].head(top_n).iloc[::-1]
                ax.barh(data['feature'], data[score_col], color=color, alpha=0.85, edgecolor='white', linewidth=0.5)
                ax.set_title(title, fontsize=13, fontweight='bold')
                ax.set_xlabel("Score")
                ax.tick_params(axis='y', labelsize=8)
        
        plt.tight_layout()
        save_figure(fig, "feature_importance_comparison")
        logger.info("Saved: feature_importance_comparison.png")
    
    def plot_correlation_heatmap(self, corr_matrix: pd.DataFrame):
        """Plot correlation heatmap for top features."""
        set_plot_style()
        
        # Use top 20 most important features from RF
        if 'random_forest' in self.importance_scores:
            top_features = self.importance_scores['random_forest'].head(20)['feature'].tolist()
            corr_subset = corr_matrix.loc[top_features, top_features]
        else:
            corr_subset = corr_matrix.iloc[:20, :20]
        
        fig, ax = plt.subplots(figsize=(14, 12))
        mask = np.triu(np.ones_like(corr_subset, dtype=bool))
        sns.heatmap(
            corr_subset, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, square=True, ax=ax, linewidths=0.5,
            annot_kws={'size': 7},
            cbar_kws={'shrink': 0.8, 'label': 'Correlation'}
        )
        ax.set_title("Feature Correlation Heatmap (Top 20 Features)", fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(fontsize=8)
        
        plt.tight_layout()
        save_figure(fig, "correlation_heatmap")
        logger.info("Saved: correlation_heatmap.png")
    
    def get_combined_ranking(self) -> pd.DataFrame:
        """Combine all ranking methods into a single score."""
        rankings = {}
        
        for method, df in self.importance_scores.items():
            score_col = [c for c in df.columns if c != 'feature' and c != 'p_value'][0]
            # Normalize scores to [0, 1]
            scores = df[score_col].values
            normalized = (scores - scores.min()) / (scores.max() - scores.min() + 1e-10)
            for feat, score in zip(df['feature'].values, normalized):
                if feat not in rankings:
                    rankings[feat] = []
                rankings[feat].append(score)
        
        combined = pd.DataFrame([
            {'feature': feat, 'combined_score': np.mean(scores)}
            for feat, scores in rankings.items()
        ]).sort_values('combined_score', ascending=False).reset_index(drop=True)
        
        return combined
    
    def run(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Execute full feature analysis pipeline."""
        logger.info("=" * 60)
        logger.info("Starting Feature Analysis")
        logger.info("=" * 60)
        
        # Run all ranking methods
        mi_ranking = self.mutual_information_ranking(X, y)
        anova_ranking = self.anova_ranking(X, y)
        rf_ranking = self.random_forest_ranking(X, y)
        corr_matrix = self.correlation_analysis(X)
        
        # Combine rankings
        combined = self.get_combined_ranking()
        logger.info(f"\nCombined Top 10 Features:")
        for i, row in combined.head(10).iterrows():
            logger.info(f"  {i+1}. {row['feature']:30s} (score: {row['combined_score']:.4f})")
        
        # Generate visualizations
        self.plot_feature_importance()
        self.plot_correlation_heatmap(corr_matrix)
        
        # Save results
        save_metrics(
            {'combined_ranking': combined.to_dict('records')},
            'feature_rankings.json'
        )
        
        logger.info("\n✓ Feature analysis complete!")
        
        return {
            'mi_ranking': mi_ranking,
            'anova_ranking': anova_ranking,
            'rf_ranking': rf_ranking,
            'corr_matrix': corr_matrix,
            'combined_ranking': combined,
        }
