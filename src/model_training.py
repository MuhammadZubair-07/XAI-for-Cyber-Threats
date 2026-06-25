"""
Model Training Module
Trains Random Forest, XGBoost, and MLP (Deep Neural Network) classifiers
for both binary (Normal/Attack) and multi-class (5 categories) classification.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import MODELS_DIR, setup_logger, ensure_directories, save_metrics

logger = setup_logger("ModelTraining")


# ─────────────────────────────────────────────────────────
# Model Configurations
# ─────────────────────────────────────────────────────────
MODEL_CONFIGS = {
    'random_forest': {
        'name': 'Random Forest',
        'params': {
            'n_estimators': 200,
            'max_depth': 25,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
            'random_state': 42,
            'n_jobs': -1,
            'class_weight': 'balanced',
        }
    },
    'xgboost': {
        'name': 'XGBoost',
        'params': {
            'n_estimators': 200,
            'max_depth': 10,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 3,
            'gamma': 0.1,
            'random_state': 42,
            'eval_metric': 'mlogloss',
            'use_label_encoder': False,
            'n_jobs': -1,
        }
    },
    'mlp': {
        'name': 'MLP (Deep Neural Network)',
        'params': {
            'hidden_layers': [128, 64, 32],
            'dropout_rate': 0.3,
            'learning_rate': 0.001,
            'epochs': 50,
            'batch_size': 256,
        }
    }
}


def train_random_forest(X_train, y_train, task='binary'):
    """Train a Random Forest classifier."""
    logger.info(f"Training Random Forest ({task})...")
    config = MODEL_CONFIGS['random_forest']['params'].copy()
    
    model = RandomForestClassifier(**config)
    
    start = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start
    
    logger.info(f"  Training time: {elapsed:.2f}s")
    logger.info(f"  Train accuracy: {model.score(X_train, y_train):.4f}")
    
    return model, elapsed


def train_xgboost(X_train, y_train, task='binary'):
    """Train an XGBoost classifier."""
    from xgboost import XGBClassifier
    
    logger.info(f"Training XGBoost ({task})...")
    config = MODEL_CONFIGS['xgboost']['params'].copy()
    
    # Compute class weights for imbalance
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    sample_weights = np.array([weights[int(c)] for c in y_train])
    
    if task == 'binary':
        config['objective'] = 'binary:logistic'
    else:
        config['objective'] = 'multi:softprob'
        config['num_class'] = len(classes)
    
    model = XGBClassifier(**config)
    
    start = time.time()
    model.fit(X_train, y_train, sample_weight=sample_weights, verbose=False)
    elapsed = time.time() - start
    
    logger.info(f"  Training time: {elapsed:.2f}s")
    logger.info(f"  Train accuracy: {model.score(X_train, y_train):.4f}")
    
    return model, elapsed


def build_mlp_model(input_dim, num_classes, config):
    """Build a Keras MLP model."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    
    # Suppress TensorFlow warnings
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    tf.get_logger().setLevel('ERROR')
    
    model = keras.Sequential(name="MLP_Threat_Detector")
    
    # Input layer
    model.add(layers.Input(shape=(input_dim,)))
    
    # Hidden layers
    for i, units in enumerate(config['hidden_layers']):
        model.add(layers.Dense(units, activation='relu', name=f"hidden_{i+1}"))
        model.add(layers.BatchNormalization(name=f"bn_{i+1}"))
        model.add(layers.Dropout(config['dropout_rate'], name=f"dropout_{i+1}"))
    
    # Output layer
    if num_classes == 2:
        model.add(layers.Dense(1, activation='sigmoid', name="output"))
        loss = 'binary_crossentropy'
    else:
        model.add(layers.Dense(num_classes, activation='softmax', name="output"))
        loss = 'sparse_categorical_crossentropy'
    
    optimizer = keras.optimizers.Adam(learning_rate=config['learning_rate'])
    model.compile(optimizer=optimizer, loss=loss, metrics=['accuracy'])
    
    return model


def train_mlp(X_train, y_train, task='binary'):
    """Train an MLP (Deep Neural Network) classifier."""
    import tensorflow as tf
    
    logger.info(f"Training MLP Deep Neural Network ({task})...")
    config = MODEL_CONFIGS['mlp']['params'].copy()
    
    num_classes = len(np.unique(y_train))
    model = build_mlp_model(X_train.shape[1], num_classes, config)
    
    model.summary(print_fn=lambda x: logger.info(f"  {x}"))
    
    # Compute class weights
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes.astype(int), weights))
    
    # Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, verbose=0),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, verbose=0),
    ]
    
    start = time.time()
    history = model.fit(
        X_train, y_train,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        validation_split=0.15,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=0,
    )
    elapsed = time.time() - start
    
    final_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    logger.info(f"  Training time: {elapsed:.2f}s")
    logger.info(f"  Final train accuracy: {final_acc:.4f}")
    logger.info(f"  Final val accuracy:   {final_val_acc:.4f}")
    
    return model, elapsed, history


class ModelTrainer:
    """Orchestrates training of all models."""
    
    def __init__(self):
        self.models = {}
        self.training_times = {}
        self.histories = {}
    
    def load_data(self):
        """Load preprocessed data."""
        data_path = os.path.join(MODELS_DIR, "processed_data.pkl")
        if not os.path.exists(data_path):
            logger.error("Processed data not found. Run data_preprocessing.py first.")
            raise FileNotFoundError(f"Not found: {data_path}")
        
        data = joblib.load(data_path)
        logger.info(f"Loaded processed data: {data['X_train'].shape[0]:,} train, {data['X_test'].shape[0]:,} test")
        return data
    
    def train_all(self, data: dict):
        """Train all models for both binary and multi-class tasks."""
        X_train = data['X_train']
        
        tasks = {
            'binary': data['y_train_binary'],
            'multi': data['y_train_multi'],
        }
        
        for task_name, y_train in tasks.items():
            logger.info(f"\n{'='*60}")
            logger.info(f"Training models for {task_name.upper()} classification")
            logger.info(f"{'='*60}")
            
            # Random Forest
            rf_model, rf_time = train_random_forest(X_train, y_train, task_name)
            self.models[f'rf_{task_name}'] = rf_model
            self.training_times[f'rf_{task_name}'] = rf_time
            
            # XGBoost
            xgb_model, xgb_time = train_xgboost(X_train, y_train, task_name)
            self.models[f'xgb_{task_name}'] = xgb_model
            self.training_times[f'xgb_{task_name}'] = xgb_time
            
            # MLP
            mlp_model, mlp_time, mlp_history = train_mlp(X_train, y_train, task_name)
            self.models[f'mlp_{task_name}'] = mlp_model
            self.training_times[f'mlp_{task_name}'] = mlp_time
            self.histories[f'mlp_{task_name}'] = mlp_history.history
    
    def save_models(self):
        """Save all trained models."""
        ensure_directories()
        
        for name, model in self.models.items():
            if 'mlp' in name:
                # Save Keras model
                model_path = os.path.join(MODELS_DIR, f"{name}_model.keras")
                model.save(model_path)
            else:
                # Save sklearn/xgboost model
                model_path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
                joblib.dump(model, model_path)
            
            logger.info(f"Saved: {model_path}")
        
        # Save training metadata
        meta = {
            'training_times': self.training_times,
            'model_configs': {k: v for k, v in MODEL_CONFIGS.items()},
            'models_trained': list(self.models.keys()),
        }
        save_metrics(meta, "training_metadata.json")
        
        # Save MLP histories
        if self.histories:
            joblib.dump(self.histories, os.path.join(MODELS_DIR, "mlp_histories.pkl"))
    
    def run(self) -> dict:
        """Execute the full training pipeline."""
        logger.info("=" * 60)
        logger.info("MODEL TRAINING PIPELINE")
        logger.info("=" * 60)
        
        data = self.load_data()
        self.train_all(data)
        self.save_models()
        
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING SUMMARY")
        logger.info("=" * 60)
        for name, t in self.training_times.items():
            logger.info(f"  {name:20s}: {t:.2f}s")
        
        logger.info("\n✓ All models trained and saved!")
        return self.models


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.run()
