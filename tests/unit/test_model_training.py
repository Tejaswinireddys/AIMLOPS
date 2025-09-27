"""
Unit tests for model training module.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock, mock_open
import sys
from pathlib import Path
import tempfile
import shutil

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from models.train_model import ModelTrainer


class TestModelTrainer:
    """Test cases for ModelTrainer class."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.trainer = ModelTrainer()
        
        # Create sample data for testing
        self.sample_X = pd.DataFrame({
            'feature_1': [1, 2, 3, 4, 5],
            'feature_2': [0.1, 0.2, 0.3, 0.4, 0.5],
            'feature_3': [10, 20, 30, 40, 50]
        })
        
        self.sample_y = pd.Series([0, 1, 0, 1, 0])
        
        # Create temporary directory for testing
        self.temp_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Cleanup test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_init(self):
        """Test ModelTrainer initialization."""
        assert self.trainer.config is not None
        assert 'models' in self.trainer.config
        assert 'cv_folds' in self.trainer.config
        assert 'scoring' in self.trainer.config
        assert self.trainer.best_model is None
        assert self.trainer.best_score == 0
    
    def test_load_data(self):
        """Test data loading."""
        # Create temporary CSV files
        X_file = Path(self.temp_dir) / "X.csv"
        y_file = Path(self.temp_dir) / "y.csv"
        
        self.sample_X.to_csv(X_file, index=False)
        self.sample_y.to_csv(y_file, index=False)
        
        X, y = self.trainer.load_data(str(X_file), str(y_file))
        
        pd.testing.assert_frame_equal(X, self.sample_X)
        pd.testing.assert_series_equal(y, self.sample_y)
    
    def test_create_optuna_objective(self):
        """Test Optuna objective function creation."""
        from sklearn.linear_model import LogisticRegression
        
        objective = self.trainer.create_optuna_objective(
            LogisticRegression,
            {'C': [0.1, 1, 10], 'penalty': ['l1', 'l2']},
            self.sample_X,
            self.sample_y
        )
        
        assert callable(objective)
        
        # Test objective function
        trial = MagicMock()
        trial.suggest_float.return_value = 1.0
        trial.suggest_categorical.return_value = 'l2'
        
        score = objective(trial)
        assert isinstance(score, (int, float))
    
    @patch('optuna.create_study')
    def test_optimize_hyperparameters(self, mock_create_study):
        """Test hyperparameter optimization."""
        from sklearn.linear_model import LogisticRegression
        
        # Mock study
        mock_study = MagicMock()
        mock_study.best_params = {'C': 1.0, 'penalty': 'l2'}
        mock_study.best_value = 0.85
        mock_create_study.return_value = mock_study
        
        best_params, best_score = self.trainer.optimize_hyperparameters(
            'logistic_regression',
            LogisticRegression,
            {'C': [0.1, 1, 10], 'penalty': ['l1', 'l2']},
            self.sample_X,
            self.sample_y
        )
        
        assert best_params == {'C': 1.0, 'penalty': 'l2'}
        assert best_score == 0.85
    
    def test_train_model(self):
        """Test model training."""
        from sklearn.linear_model import LogisticRegression
        
        model = self.trainer.train_model(
            'logistic_regression',
            LogisticRegression,
            {'C': 1.0, 'penalty': 'l2'},
            self.sample_X,
            self.sample_y
        )
        
        assert model is not None
        assert hasattr(model, 'predict')
        assert hasattr(model, 'predict_proba')
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        from sklearn.linear_model import LogisticRegression
        
        model = LogisticRegression(random_state=42)
        model.fit(self.sample_X, self.sample_y)
        
        metrics = self.trainer.evaluate_model(model, self.sample_X, self.sample_y, 'test_model')
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'cv_mean' in metrics
        assert 'cv_std' in metrics
        
        # Check metric values are reasonable
        assert 0 <= metrics['accuracy'] <= 1
        assert 0 <= metrics['precision'] <= 1
        assert 0 <= metrics['recall'] <= 1
        assert 0 <= metrics['f1_score'] <= 1
    
    @patch('mlflow.start_run')
    def test_log_model_to_mlflow(self, mock_start_run):
        """Test MLflow model logging."""
        from sklearn.linear_model import LogisticRegression
        
        model = LogisticRegression(random_state=42)
        model.fit(self.sample_X, self.sample_y)
        
        metrics = {'accuracy': 0.85, 'precision': 0.80, 'recall': 0.75}
        best_params = {'C': 1.0, 'penalty': 'l2'}
        
        # Mock MLflow context manager
        mock_context = MagicMock()
        mock_start_run.return_value.__enter__.return_value = mock_context
        
        self.trainer.log_model_to_mlflow(model, metrics, 'test_model', best_params)
        
        # Check MLflow was called
        mock_start_run.assert_called_once()
    
    def test_train_all_models(self):
        """Test training all models."""
        # Mock the optimization and training methods
        with patch.object(self.trainer, 'optimize_hyperparameters') as mock_optimize, \
             patch.object(self.trainer, 'train_model') as mock_train, \
             patch.object(self.trainer, 'evaluate_model') as mock_evaluate, \
             patch.object(self.trainer, 'log_model_to_mlflow') as mock_log:
            
            # Setup mocks
            mock_optimize.return_value = ({'C': 1.0}, 0.85)
            mock_train.return_value = MagicMock()
            mock_evaluate.return_value = {'accuracy': 0.85, 'precision': 0.80}
            
            results = self.trainer.train_all_models(self.sample_X, self.sample_y)
            
            # Check results structure
            assert isinstance(results, dict)
            assert len(results) > 0
            
            for model_name, result in results.items():
                assert 'model' in result
                assert 'best_params' in result
                assert 'best_score' in result
                assert 'metrics' in result
    
    def test_save_models(self):
        """Test saving models."""
        # Create mock results
        mock_model = MagicMock()
        results = {
            'test_model': {
                'model': mock_model,
                'best_params': {'C': 1.0},
                'best_score': 0.85,
                'metrics': {'accuracy': 0.85}
            }
        }
        
        with patch('joblib.dump') as mock_dump, \
             patch('json.dump') as mock_json_dump:
            
            self.trainer.save_models(results, self.temp_dir)
            
            # Check models were saved
            mock_dump.assert_called()
            mock_json_dump.assert_called()
    
    def test_run_training_pipeline(self):
        """Test complete training pipeline."""
        # Mock all the methods
        with patch.object(self.trainer, 'load_data') as mock_load, \
             patch.object(self.trainer, 'train_all_models') as mock_train, \
             patch.object(self.trainer, 'save_models') as mock_save:
            
            # Setup mocks
            mock_load.return_value = (self.sample_X, self.sample_y)
            mock_train.return_value = {'test_model': {'model': MagicMock(), 'best_score': 0.85}}
            
            self.trainer.run_training_pipeline(
                'test_X.csv', 'test_y.csv', self.temp_dir
            )
            
            # Check methods were called
            mock_load.assert_called_once()
            mock_train.assert_called_once()
            mock_save.assert_called_once()
    
    def test_config_loading(self):
        """Test configuration loading."""
        # Test with default config
        trainer = ModelTrainer()
        assert trainer.config is not None
        
        # Test with custom config file
        config_content = """
models:
  logistic_regression:
    class: sklearn.linear_model.LogisticRegression
    params:
      C: [0.1, 1, 10]
      penalty: [l1, l2]
cv_folds: 3
scoring: accuracy
"""
        config_file = Path(self.temp_dir) / "test_config.yaml"
        config_file.write_text(config_content)
        
        trainer = ModelTrainer(str(config_file))
        assert trainer.config['cv_folds'] == 3
        assert trainer.config['scoring'] == 'accuracy'
    
    def test_model_training_with_different_algorithms(self):
        """Test training with different algorithms."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        
        # Test Logistic Regression
        model_lr = self.trainer.train_model(
            'logistic_regression',
            LogisticRegression,
            {'C': 1.0, 'penalty': 'l2'},
            self.sample_X,
            self.sample_y
        )
        
        assert model_lr is not None
        assert hasattr(model_lr, 'predict')
        
        # Test Random Forest
        model_rf = self.trainer.train_model(
            'random_forest',
            RandomForestClassifier,
            {'n_estimators': 100, 'max_depth': 10},
            self.sample_X,
            self.sample_y
        )
        
        assert model_rf is not None
        assert hasattr(model_rf, 'predict')
    
    def test_model_evaluation_metrics(self):
        """Test model evaluation metrics."""
        from sklearn.linear_model import LogisticRegression
        
        model = LogisticRegression(random_state=42)
        model.fit(self.sample_X, self.sample_y)
        
        metrics = self.trainer.evaluate_model(model, self.sample_X, self.sample_y, 'test_model')
        
        # Check all required metrics are present
        required_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'cv_mean', 'cv_std']
        for metric in required_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], (int, float))
    
    def test_model_training_with_imbalanced_data(self):
        """Test model training with imbalanced data."""
        # Create imbalanced data
        imbalanced_X = pd.DataFrame({
            'feature_1': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            'feature_2': [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        })
        imbalanced_y = pd.Series([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])  # 90% class 0, 10% class 1
        
        from sklearn.linear_model import LogisticRegression
        
        model = self.trainer.train_model(
            'logistic_regression',
            LogisticRegression,
            {'C': 1.0, 'penalty': 'l2'},
            imbalanced_X,
            imbalanced_y
        )
        
        assert model is not None
        assert hasattr(model, 'predict')
    
    def test_model_training_with_missing_values(self):
        """Test model training with missing values."""
        # Create data with missing values
        X_with_missing = self.sample_X.copy()
        X_with_missing.loc[0, 'feature_1'] = np.nan
        
        from sklearn.linear_model import LogisticRegression
        
        # Should handle missing values gracefully
        with pytest.raises(ValueError):  # Most sklearn models don't handle NaN
            self.trainer.train_model(
                'logistic_regression',
                LogisticRegression,
                {'C': 1.0, 'penalty': 'l2'},
                X_with_missing,
                self.sample_y
            )
    
    def test_model_training_performance(self):
        """Test model training performance."""
        # Create larger dataset
        large_X = pd.DataFrame({
            'feature_1': np.random.randn(1000),
            'feature_2': np.random.randn(1000),
            'feature_3': np.random.randn(1000)
        })
        large_y = pd.Series(np.random.randint(0, 2, 1000))
        
        from sklearn.linear_model import LogisticRegression
        
        model = self.trainer.train_model(
            'logistic_regression',
            LogisticRegression,
            {'C': 1.0, 'penalty': 'l2'},
            large_X,
            large_y
        )
        
        assert model is not None
        assert hasattr(model, 'predict')
    
    def test_model_training_edge_cases(self):
        """Test model training edge cases."""
        # Test with single sample
        single_X = self.sample_X.iloc[[0]]
        single_y = self.sample_y.iloc[[0]]
        
        from sklearn.linear_model import LogisticRegression
        
        # Should handle single sample gracefully
        with pytest.raises(ValueError):  # Need at least 2 samples for cross-validation
            self.trainer.train_model(
                'logistic_regression',
                LogisticRegression,
                {'C': 1.0, 'penalty': 'l2'},
                single_X,
                single_y
            )
    
    def test_model_training_data_types(self):
        """Test model training with different data types."""
        # Test with different data types
        X_mixed_types = pd.DataFrame({
            'int_feature': [1, 2, 3, 4, 5],
            'float_feature': [1.1, 2.2, 3.3, 4.4, 5.5],
            'bool_feature': [True, False, True, False, True]
        })
        
        from sklearn.linear_model import LogisticRegression
        
        model = self.trainer.train_model(
            'logistic_regression',
            LogisticRegression,
            {'C': 1.0, 'penalty': 'l2'},
            X_mixed_types,
            self.sample_y
        )
        
        assert model is not None
        assert hasattr(model, 'predict')
