"""
Model training module for customer churn prediction.

This module handles model training, hyperparameter tuning,
and experiment tracking using MLflow and Optuna.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import joblib
import yaml
import json
from datetime import datetime

# ML libraries
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb

# Hyperparameter tuning
import optuna
from optuna.samplers import TPESampler

# MLOps
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import mlflow.lightgbm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """Handles model training and hyperparameter optimization."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.experiment_name = "customer_churn_prediction"
        
        # Initialize MLflow
        self._setup_mlflow()
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load model training configuration."""
        default_config = {
            'models': {
                'logistic_regression': {
                    'class': LogisticRegression,
                    'params': {
                        'C': [0.1, 1, 10, 100],
                        'penalty': ['l1', 'l2'],
                        'solver': ['liblinear', 'saga']
                    }
                },
                'random_forest': {
                    'class': RandomForestClassifier,
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [10, 20, None],
                        'min_samples_split': [2, 5, 10],
                        'min_samples_leaf': [1, 2, 4]
                    }
                },
                'xgboost': {
                    'class': xgb.XGBClassifier,
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'subsample': [0.8, 0.9, 1.0]
                    }
                },
                'lightgbm': {
                    'class': lgb.LGBMClassifier,
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'num_leaves': [31, 62, 93]
                    }
                }
            },
            'cv_folds': 5,
            'scoring': 'roc_auc',
            'random_state': 42,
            'test_size': 0.2,
            'optimization_trials': 50,
            'early_stopping_rounds': 10
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                default_config.update(config)
        
        return default_config
    
    def _setup_mlflow(self):
        """Setup MLflow tracking."""
        try:
            mlflow.set_experiment(self.experiment_name)
            logger.info(f"MLflow experiment '{self.experiment_name}' set up successfully")
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}")
    
    def load_data(self, X_path: str, y_path: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Load training data."""
        logger.info(f"Loading data from {X_path} and {y_path}")
        
        X = pd.read_csv(X_path)
        y = pd.read_csv(y_path).squeeze()
        
        logger.info(f"Loaded {len(X)} samples with {len(X.columns)} features")
        return X, y
    
    def create_optuna_objective(self, model_class, model_params: Dict, X: pd.DataFrame, y: pd.Series) -> callable:
        """Create Optuna objective function for hyperparameter optimization."""
        
        def objective(trial):
            # Sample hyperparameters
            params = {}
            for param_name, param_values in model_params.items():
                if isinstance(param_values, list):
                    if all(isinstance(x, (int, float)) for x in param_values):
                        if all(isinstance(x, int) for x in param_values):
                            params[param_name] = trial.suggest_int(param_name, min(param_values), max(param_values))
                        else:
                            params[param_name] = trial.suggest_float(param_name, min(param_values), max(param_values))
                    else:
                        params[param_name] = trial.suggest_categorical(param_name, param_values)
                elif isinstance(param_values, dict):
                    # Handle nested parameter spaces
                    for nested_param, nested_values in param_values.items():
                        full_param_name = f"{param_name}_{nested_param}"
                        if isinstance(nested_values, list):
                            params[nested_param] = trial.suggest_categorical(full_param_name, nested_values)
            
            # Create and train model
            model = model_class(**params, random_state=self.config['random_state'])
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, X, y,
                cv=StratifiedKFold(n_splits=self.config['cv_folds'], shuffle=True, random_state=self.config['random_state']),
                scoring=self.config['scoring']
            )
            
            return cv_scores.mean()
        
        return objective
    
    def optimize_hyperparameters(self, model_name: str, model_class, model_params: Dict, 
                                X: pd.DataFrame, y: pd.Series) -> Tuple[Any, float]:
        """Optimize hyperparameters using Optuna."""
        logger.info(f"Optimizing hyperparameters for {model_name}...")
        
        # Create objective function
        objective = self.create_optuna_objective(model_class, model_params, X, y)
        
        # Create study
        study = optuna.create_study(
            direction='maximize',
            sampler=TPESampler(seed=self.config['random_state'])
        )
        
        # Optimize
        study.optimize(
            objective,
            n_trials=self.config['optimization_trials'],
            show_progress_bar=True
        )
        
        # Get best parameters and score
        best_params = study.best_params
        best_score = study.best_value
        
        logger.info(f"Best {model_name} score: {best_score:.4f}")
        logger.info(f"Best {model_name} parameters: {best_params}")
        
        return best_params, best_score
    
    def train_model(self, model_name: str, model_class, best_params: Dict, 
                   X: pd.DataFrame, y: pd.Series) -> Any:
        """Train model with best parameters."""
        logger.info(f"Training {model_name} with best parameters...")
        
        # Create model with best parameters
        model = model_class(**best_params, random_state=self.config['random_state'])
        
        # Train model
        model.fit(X, y)
        
        logger.info(f"{model_name} training completed")
        return model
    
    def evaluate_model(self, model: Any, X: pd.DataFrame, y: pd.Series, 
                      model_name: str) -> Dict[str, float]:
        """Evaluate model performance."""
        logger.info(f"Evaluating {model_name}...")
        
        # Make predictions
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y, y_pred_proba)
        
        # Cross-validation score
        cv_scores = cross_val_score(
            model, X, y,
            cv=StratifiedKFold(n_splits=self.config['cv_folds'], shuffle=True, random_state=self.config['random_state']),
            scoring=self.config['scoring']
        )
        metrics['cv_mean'] = cv_scores.mean()
        metrics['cv_std'] = cv_scores.std()
        
        logger.info(f"{model_name} evaluation completed")
        return metrics
    
    def log_model_to_mlflow(self, model: Any, metrics: Dict[str, float], 
                           model_name: str, best_params: Dict):
        """Log model and metrics to MLflow."""
        try:
            with mlflow.start_run(run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                # Log parameters
                mlflow.log_params(best_params)
                
                # Log metrics
                mlflow.log_metrics(metrics)
                
                # Log model
                if model_name == 'xgboost':
                    mlflow.xgboost.log_model(model, "model")
                elif model_name == 'lightgbm':
                    mlflow.lightgbm.log_model(model, "model")
                else:
                    mlflow.sklearn.log_model(model, "model")
                
                logger.info(f"Logged {model_name} to MLflow")
        except Exception as e:
            logger.warning(f"Failed to log {model_name} to MLflow: {e}")
    
    def train_all_models(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
        """Train all models with hyperparameter optimization."""
        logger.info("Starting model training pipeline...")
        
        results = {}
        
        for model_name, model_config in self.config['models'].items():
            logger.info(f"Processing {model_name}...")
            
            try:
                # Optimize hyperparameters
                best_params, best_score = self.optimize_hyperparameters(
                    model_name, model_config['class'], model_config['params'], X, y
                )
                
                # Train model with best parameters
                model = self.train_model(model_name, model_config['class'], best_params, X, y)
                
                # Evaluate model
                metrics = self.evaluate_model(model, X, y, model_name)
                
                # Log to MLflow
                self.log_model_to_mlflow(model, metrics, model_name, best_params)
                
                # Store results
                results[model_name] = {
                    'model': model,
                    'best_params': best_params,
                    'best_score': best_score,
                    'metrics': metrics
                }
                
                # Update best model
                if best_score > self.best_score:
                    self.best_model = model
                    self.best_score = best_score
                    logger.info(f"New best model: {model_name} with score {best_score:.4f}")
                
            except Exception as e:
                logger.error(f"Failed to train {model_name}: {e}")
                continue
        
        logger.info(f"Model training completed. Best model score: {self.best_score:.4f}")
        return results
    
    def save_models(self, results: Dict[str, Any], output_dir: str = "models"):
        """Save trained models and results."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save individual models
        for model_name, result in results.items():
            model_path = output_path / f"{model_name}_model.pkl"
            joblib.dump(result['model'], model_path)
            logger.info(f"Saved {model_name} to {model_path}")
        
        # Save best model
        if self.best_model is not None:
            best_model_path = output_path / "best_model.pkl"
            joblib.dump(self.best_model, best_model_path)
            logger.info(f"Saved best model to {best_model_path}")
        
        # Save results summary
        results_summary = {}
        for model_name, result in results.items():
            results_summary[model_name] = {
                'best_score': result['best_score'],
                'metrics': result['metrics']
            }
        
        with open(output_path / "training_results.json", 'w') as f:
            json.dump(results_summary, f, indent=2, default=str)
        
        logger.info(f"All models saved to {output_path}")
    
    def run_training_pipeline(self, X_path: str, y_path: str, output_dir: str = "models"):
        """Run complete training pipeline."""
        logger.info("Starting complete training pipeline...")
        
        # Load data
        X, y = self.load_data(X_path, y_path)
        
        # Train all models
        results = self.train_all_models(X, y)
        
        # Save models and results
        self.save_models(results, output_dir)
        
        # Print summary
        print("\n" + "="*50)
        print("TRAINING RESULTS SUMMARY")
        print("="*50)
        
        for model_name, result in results.items():
            print(f"\n{model_name.upper()}:")
            print(f"  Best CV Score: {result['best_score']:.4f}")
            print(f"  Accuracy: {result['metrics']['accuracy']:.4f}")
            print(f"  Precision: {result['metrics']['precision']:.4f}")
            print(f"  Recall: {result['metrics']['recall']:.4f}")
            print(f"  F1-Score: {result['metrics']['f1_score']:.4f}")
            if 'roc_auc' in result['metrics']:
                print(f"  ROC-AUC: {result['metrics']['roc_auc']:.4f}")
        
        print(f"\nBest Model: {max(results.keys(), key=lambda k: results[k]['best_score'])}")
        print(f"Best Score: {self.best_score:.4f}")
        
        logger.info("Training pipeline completed successfully")


def main():
    """Main function to run model training."""
    trainer = ModelTrainer()
    
    # Run training pipeline
    trainer.run_training_pipeline(
        X_path='data/processed/engineered_features.csv',
        y_path='data/processed/target.csv',
        output_dir='models'
    )


if __name__ == "__main__":
    main()

