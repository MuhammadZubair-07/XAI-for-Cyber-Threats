"""
Data Preprocessing Module for NSL-KDD Dataset
Handles loading, cleaning, encoding, scaling, and splitting the dataset.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    RAW_DATA_DIR, MODELS_DIR, METRICS_DIR,
    NSL_KDD_COLUMNS, ATTACK_CATEGORY_MAP,
    setup_logger, ensure_directories, save_metrics
)

logger = setup_logger("DataPreprocessing")


class DataPreprocessor:
    """
    Preprocesses the NSL-KDD dataset for machine learning.
    
    Pipeline:
    1. Load raw data with proper column names
    2. Map attack labels to 5 categories (Normal, DoS, Probe, R2L, U2R)
    3. Create binary labels (Normal=0, Attack=1)
    4. Encode categorical features (protocol_type, service, flag)
    5. Scale numerical features with MinMaxScaler
    6. Split into train/test sets
    """
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = MinMaxScaler()
        self.feature_names = []
        self.categorical_cols = ['protocol_type', 'service', 'flag']
        self.binary_label_map = {'Normal': 0, 'DoS': 1, 'Probe': 1, 'R2L': 1, 'U2R': 1}
        self.multi_label_map = {'Normal': 0, 'DoS': 1, 'Probe': 2, 'R2L': 3, 'U2R': 4}
        
    def load_data(self) -> tuple:
        """Load NSL-KDD train and test data."""
        logger.info("Loading NSL-KDD dataset...")
        
        train_path = os.path.join(RAW_DATA_DIR, "KDDTrain+.txt")
        test_path = os.path.join(RAW_DATA_DIR, "KDDTest+.txt")
        
        if not os.path.exists(train_path):
            logger.error(f"Training data not found at {train_path}")
            logger.info("Run 'python data/download_data.py' first to download the dataset.")
            raise FileNotFoundError(f"Training data not found: {train_path}")
        
        # Load with column names
        train_df = pd.read_csv(train_path, names=NSL_KDD_COLUMNS, header=None)
        test_df = pd.read_csv(test_path, names=NSL_KDD_COLUMNS, header=None)
        
        logger.info(f"Training set: {train_df.shape[0]:,} samples, {train_df.shape[1]} features")
        logger.info(f"Test set:     {test_df.shape[0]:,} samples, {test_df.shape[1]} features")
        
        return train_df, test_df
    
    def map_attack_categories(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map specific attack names to their categories."""
        df = df.copy()
        
        # Clean labels (remove trailing dots if present)
        df['label'] = df['label'].str.strip().str.rstrip('.')
        
        # Map to categories
        df['attack_category'] = df['label'].map(ATTACK_CATEGORY_MAP)
        
        # Handle unknown attacks — map to nearest category or 'Unknown'
        unknown = df['attack_category'].isna()
        if unknown.any():
            unknown_labels = df.loc[unknown, 'label'].unique()
            logger.warning(f"Unknown attack labels found: {unknown_labels}")
            df.loc[unknown, 'attack_category'] = 'DoS'  # Default to DoS
        
        # Create binary label (Normal=0, Attack=1)
        df['binary_label'] = (df['attack_category'] != 'Normal').astype(int)
        
        # Create multi-class numeric label
        df['multi_label'] = df['attack_category'].map(self.multi_label_map)
        
        # Log distribution
        logger.info("\nAttack Category Distribution:")
        for cat, count in df['attack_category'].value_counts().items():
            pct = count / len(df) * 100
            logger.info(f"  {cat:8s}: {count:>7,} ({pct:5.1f}%)")
        
        return df
    
    def encode_categorical(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple:
        """Label-encode categorical features."""
        logger.info("Encoding categorical features...")
        
        train_df = train_df.copy()
        test_df = test_df.copy()
        
        for col in self.categorical_cols:
            le = LabelEncoder()
            # Fit on combined unique values to handle unseen categories in test
            combined_values = pd.concat([train_df[col], test_df[col]]).unique()
            le.fit(combined_values)
            
            train_df[col] = le.transform(train_df[col])
            test_df[col] = le.transform(test_df[col])
            
            self.label_encoders[col] = le
            logger.info(f"  {col}: {len(le.classes_)} unique values encoded")
        
        return train_df, test_df
    
    def prepare_features(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple:
        """
        Prepare feature matrices and labels.
        Returns: X_train, X_test, y_train_binary, y_test_binary,
                 y_train_multi, y_test_multi, feature_names
        """
        # Drop non-feature columns
        drop_cols = ['label', 'difficulty_level', 'attack_category', 'binary_label', 'multi_label']
        
        feature_cols = [c for c in train_df.columns if c not in drop_cols]
        self.feature_names = feature_cols
        
        X_train = train_df[feature_cols].values.astype(np.float64)
        X_test = test_df[feature_cols].values.astype(np.float64)
        
        # Handle any NaN/inf
        X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Scale features
        logger.info("Scaling features with MinMaxScaler...")
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        # Labels
        y_train_binary = train_df['binary_label'].values
        y_test_binary = test_df['binary_label'].values
        y_train_multi = train_df['multi_label'].values
        y_test_multi = test_df['multi_label'].values
        
        logger.info(f"Feature matrix shape: {X_train.shape}")
        logger.info(f"Binary labels — Train: Normal={np.sum(y_train_binary==0)}, Attack={np.sum(y_train_binary==1)}")
        logger.info(f"Binary labels — Test:  Normal={np.sum(y_test_binary==0)}, Attack={np.sum(y_test_binary==1)}")
        
        return (X_train, X_test, y_train_binary, y_test_binary,
                y_train_multi, y_test_multi, feature_cols)
    
    def save_preprocessor(self):
        """Save preprocessing artifacts for later use (dashboard, inference)."""
        ensure_directories()
        
        artifacts = {
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'categorical_cols': self.categorical_cols,
            'binary_label_map': self.binary_label_map,
            'multi_label_map': self.multi_label_map,
        }
        
        save_path = os.path.join(MODELS_DIR, "preprocessor.pkl")
        joblib.dump(artifacts, save_path)
        logger.info(f"Preprocessor saved to {save_path}")
        return save_path
    
    @staticmethod
    def load_preprocessor():
        """Load saved preprocessing artifacts."""
        load_path = os.path.join(MODELS_DIR, "preprocessor.pkl")
        return joblib.load(load_path)
    
    def run(self) -> dict:
        """
        Execute the full preprocessing pipeline.
        Returns a dictionary with all processed data.
        """
        logger.info("=" * 60)
        logger.info("Starting Data Preprocessing Pipeline")
        logger.info("=" * 60)
        
        # 1. Load data
        train_df, test_df = self.load_data()
        
        # 2. Map attack categories
        train_df = self.map_attack_categories(train_df)
        test_df = self.map_attack_categories(test_df)
        
        # 3. Encode categoricals
        train_df, test_df = self.encode_categorical(train_df, test_df)
        
        # 4. Prepare feature matrices
        (X_train, X_test, y_train_binary, y_test_binary,
         y_train_multi, y_test_multi, feature_names) = self.prepare_features(train_df, test_df)
        
        # 5. Save preprocessor
        self.save_preprocessor()
        
        # 6. Save processed data
        data_dict = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train_binary': y_train_binary,
            'y_test_binary': y_test_binary,
            'y_train_multi': y_train_multi,
            'y_test_multi': y_test_multi,
            'feature_names': feature_names,
            'train_df': train_df,
            'test_df': test_df,
        }
        
        # Save for quick loading
        processed_path = os.path.join(MODELS_DIR, "processed_data.pkl")
        joblib.dump(data_dict, processed_path)
        logger.info(f"Processed data saved to {processed_path}")
        
        # Save dataset statistics
        stats = {
            'train_samples': int(X_train.shape[0]),
            'test_samples': int(X_test.shape[0]),
            'n_features': int(X_train.shape[1]),
            'feature_names': feature_names,
            'train_binary_distribution': {
                'Normal': int(np.sum(y_train_binary == 0)),
                'Attack': int(np.sum(y_train_binary == 1)),
            },
            'test_binary_distribution': {
                'Normal': int(np.sum(y_test_binary == 0)),
                'Attack': int(np.sum(y_test_binary == 1)),
            },
            'train_multi_distribution': {
                cat: int(np.sum(y_train_multi == idx))
                for cat, idx in self.multi_label_map.items()
            },
            'test_multi_distribution': {
                cat: int(np.sum(y_test_multi == idx))
                for cat, idx in self.multi_label_map.items()
            },
        }
        save_metrics(stats, "dataset_statistics.json")
        
        logger.info("\n✓ Preprocessing pipeline complete!")
        return data_dict


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    data = preprocessor.run()
