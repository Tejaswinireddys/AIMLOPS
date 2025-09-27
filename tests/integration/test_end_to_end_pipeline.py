"""
Integration tests for end-to-end MLOps pipeline.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
import sys
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from data.collect_data import DataCollector
from data.preprocess_data import DataPreprocessor
from features.build_features import FeatureEngineer
from models.train_model import ModelTrainer
from models.evaluate_model import ModelEvaluator
from api.main import app
from fastapi.testclient import TestClient


class TestEndToEndPipeline:
    """Integration tests for complete MLOps pipeline."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.temp_dir) / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Create sample data
        self.sample_data = pd.DataFrame({
            'customer_id': [f'CUST_{i:03d}' for i in range(100)],
            'age': np.random.randint(18, 80, 100),
            'gender': np.random.choice(['Male', 'Female'], 100),
            'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 100),
            'marital_status': np.random.choice(['Single', 'Married', 'Divorced'], 100),
            'income': np.random.randint(30000, 150000, 100),
            'tenure_months': np.random.randint(1, 60, 100),
            'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], 100),
            'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], 100),
            'phone_service': np.random.choice(['Yes', 'No'], 100),
            'multiple_lines': np.random.choice(['Yes', 'No', 'No phone service'], 100),
            'online_security': np.random.choice(['Yes', 'No', 'No internet service'], 100),
            'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], 100),
            'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], 100),
            'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], 100),
            'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], 100),
            'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], 100),
            'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], 100),
            'paperless_billing': np.random.choice(['Yes', 'No'], 100),
            'monthly_charges': np.random.uniform(20, 120, 100),
            'total_charges': np.random.uniform(100, 5000, 100),
            'calls_made': np.random.randint(0, 100, 100),
            'calls_duration': np.random.uniform(0, 500, 100),
            'data_usage_gb': np.random.uniform(0, 100, 100),
            'support_tickets': np.random.randint(0, 10, 100),
            'last_interaction_days': np.random.randint(0, 90, 100),
            'churn': np.random.choice([0, 1], 100, p=[0.7, 0.3])
        })
        
        # Save sample data
        self.sample_data.to_csv(self.data_dir / "raw_customer_data.csv", index=False)
    
    def teardown_method(self):
        """Cleanup test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_data_collection_to_preprocessing(self):
        """Test data collection and preprocessing integration."""
        # Data collection
        collector = DataCollector(str(self.data_dir / "raw"))
        all_data = collector.collect_all_data()
        
        assert 'synthetic' in all_data
        assert len(all_data['synthetic']) > 0
        
        # Data preprocessing
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        # Check preprocessing results
        assert 'X_train' in processed_data
        assert 'X_test' in processed_data
        assert 'y_train' in processed_data
        assert 'y_test' in processed_data
        
        # Check data shapes
        assert len(processed_data['X_train']) + len(processed_data['X_test']) == len(df)
        assert len(processed_data['y_train']) + len(processed_data['y_test']) == len(df)
        
        # Check no missing values
        assert not processed_data['X_train'].isnull().any().any()
        assert not processed_data['X_test'].isnull().any().any()
    
    def test_preprocessing_to_feature_engineering(self):
        """Test preprocessing to feature engineering integration."""
        # Preprocessing
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        # Feature engineering
        feature_engineer = FeatureEngineer()
        
        # Train features
        train_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_train'], processed_data['y_train']], axis=1),
            target_col='churn',
            fit=True
        )
        
        # Test features
        test_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_test'], processed_data['y_test']], axis=1),
            target_col='churn',
            fit=False
        )
        
        # Check feature engineering results
        assert 'X' in train_features
        assert 'y' in train_features
        assert 'feature_names' in train_features
        
        # Check feature shapes
        assert train_features['X'].shape[1] > processed_data['X_train'].shape[1]  # More features
        assert test_features['X'].shape[1] == train_features['X'].shape[1]  # Same number of features
    
    def test_feature_engineering_to_model_training(self):
        """Test feature engineering to model training integration."""
        # Preprocessing
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        # Feature engineering
        feature_engineer = FeatureEngineer()
        train_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_train'], processed_data['y_train']], axis=1),
            target_col='churn',
            fit=True
        )
        
        # Model training
        trainer = ModelTrainer()
        
        # Mock MLflow to avoid external dependencies
        with patch('mlflow.set_experiment'), \
             patch('mlflow.start_run'), \
             patch('optuna.create_study') as mock_study:
            
            # Mock study
            mock_study.return_value.best_params = {'C': 1.0, 'penalty': 'l2'}
            mock_study.return_value.best_value = 0.85
            
            # Save features for training
            train_features['X'].to_csv(self.data_dir / "engineered_features.csv", index=False)
            train_features['y'].to_csv(self.data_dir / "target.csv", index=False)
            
            # Train models
            results = trainer.train_all_models(train_features['X'], train_features['y'])
            
            # Check training results
            assert isinstance(results, dict)
            assert len(results) > 0
            
            for model_name, result in results.items():
                assert 'model' in result
                assert 'best_params' in result
                assert 'best_score' in result
                assert 'metrics' in result
    
    def test_model_training_to_evaluation(self):
        """Test model training to evaluation integration."""
        # Preprocessing
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        # Feature engineering
        feature_engineer = FeatureEngineer()
        train_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_train'], processed_data['y_train']], axis=1),
            target_col='churn',
            fit=True
        )
        
        test_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_test'], processed_data['y_test']], axis=1),
            target_col='churn',
            fit=False
        )
        
        # Model training
        trainer = ModelTrainer()
        
        with patch('mlflow.set_experiment'), \
             patch('mlflow.start_run'), \
             patch('optuna.create_study') as mock_study:
            
            mock_study.return_value.best_params = {'C': 1.0, 'penalty': 'l2'}
            mock_study.return_value.best_value = 0.85
            
            results = trainer.train_all_models(train_features['X'], train_features['y'])
            
            # Model evaluation
            evaluator = ModelEvaluator(str(self.temp_dir / "evaluation_results"))
            
            # Get best model
            best_model = max(results.values(), key=lambda x: x['best_score'])['model']
            
            # Evaluate model
            evaluation_results = evaluator.evaluate_model_comprehensive(
                best_model,
                test_features['X'],
                test_features['y'],
                train_features['feature_names'],
                "Best_Model"
            )
            
            # Check evaluation results
            assert 'model_name' in evaluation_results
            assert 'metrics' in evaluation_results
            assert 'classification_report' in evaluation_results
            
            # Check metrics
            metrics = evaluation_results['metrics']
            assert 'accuracy' in metrics
            assert 'precision' in metrics
            assert 'recall' in metrics
            assert 'f1_score' in metrics
    
    def test_complete_pipeline_with_api(self):
        """Test complete pipeline with API integration."""
        # Run complete pipeline
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        feature_engineer = FeatureEngineer()
        train_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_train'], processed_data['y_train']], axis=1),
            target_col='churn',
            fit=True
        )
        
        trainer = ModelTrainer()
        
        with patch('mlflow.set_experiment'), \
             patch('mlflow.start_run'), \
             patch('optuna.create_study') as mock_study:
            
            mock_study.return_value.best_params = {'C': 1.0, 'penalty': 'l2'}
            mock_study.return_value.best_value = 0.85
            
            results = trainer.train_all_models(train_features['X'], train_features['y'])
            
            # Save model for API
            best_model = max(results.values(), key=lambda x: x['best_score'])['model']
            import joblib
            joblib.dump(best_model, self.temp_dir / "best_model.pkl")
            
            # Save feature metadata
            import pickle
            with open(self.temp_dir / "feature_metadata.pkl", 'wb') as f:
                pickle.dump({
                    'feature_names': train_features['feature_names'],
                    'feature_encoders': train_features['feature_encoders'],
                    'feature_scalers': train_features['feature_scalers'],
                    'feature_selectors': train_features['feature_selectors']
                }, f)
            
            # Test API
            client = TestClient(app)
            
            # Mock model loading in API
            with patch('api.main.load_model') as mock_load:
                mock_load.return_value = None
                
                # Test health check
                response = client.get("/health")
                assert response.status_code == 200
                
                # Test model info
                response = client.get("/model/info")
                assert response.status_code == 200
    
    def test_data_quality_throughout_pipeline(self):
        """Test data quality throughout the pipeline."""
        # Start with data collection
        collector = DataCollector(str(self.data_dir / "raw"))
        all_data = collector.collect_all_data()
        
        # Check initial data quality
        df = all_data['synthetic']
        assert not df.isnull().any().any()
        assert df['churn'].nunique() == 2
        assert df['churn'].dtype in ['int64', 'int32']
        
        # Preprocessing
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.preprocess_pipeline(df)
        
        # Check preprocessing quality
        assert not processed_data['X_train'].isnull().any().any()
        assert not processed_data['X_test'].isnull().any().any()
        assert processed_data['y_train'].dtype in ['int64', 'int32']
        assert processed_data['y_test'].dtype in ['int64', 'int32']
        
        # Feature engineering
        feature_engineer = FeatureEngineer()
        train_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_train'], processed_data['y_train']], axis=1),
            target_col='churn',
            fit=True
        )
        
        # Check feature engineering quality
        assert not train_features['X'].isnull().any().any()
        assert train_features['X'].shape[1] > 0
        assert len(train_features['feature_names']) > 0
    
    def test_pipeline_performance(self):
        """Test pipeline performance with larger dataset."""
        # Create larger dataset
        large_data = pd.concat([self.sample_data] * 10, ignore_index=True)
        large_data.to_csv(self.data_dir / "large_customer_data.csv", index=False)
        
        # Run pipeline
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "large_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        # Check performance
        assert len(processed_data['X_train']) > 0
        assert len(processed_data['X_test']) > 0
        
        # Feature engineering
        feature_engineer = FeatureEngineer()
        train_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_train'], processed_data['y_train']], axis=1),
            target_col='churn',
            fit=True
        )
        
        # Check feature engineering performance
        assert train_features['X'].shape[0] > 0
        assert train_features['X'].shape[1] > 0
    
    def test_pipeline_error_handling(self):
        """Test pipeline error handling."""
        # Test with invalid data
        invalid_data = pd.DataFrame({
            'customer_id': ['CUST_001'],
            'age': [np.nan],  # Missing value
            'churn': [1]
        })
        invalid_data.to_csv(self.data_dir / "invalid_data.csv", index=False)
        
        # Should handle invalid data gracefully
        preprocessor = DataPreprocessor()
        try:
            df = preprocessor.load_data(str(self.data_dir / "invalid_data.csv"))
            processed_data = preprocessor.preprocess_pipeline(df)
            # Should either clean the data or raise appropriate error
        except Exception as e:
            # Should handle errors gracefully
            assert isinstance(e, (ValueError, KeyError, TypeError))
    
    def test_pipeline_reproducibility(self):
        """Test pipeline reproducibility."""
        # Run pipeline twice with same data
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        
        # First run
        processed_data_1 = preprocessor.preprocess_pipeline(df)
        
        # Second run
        processed_data_2 = preprocessor.preprocess_pipeline(df)
        
        # Results should be similar (allowing for random splits)
        assert len(processed_data_1['X_train']) == len(processed_data_2['X_train'])
        assert len(processed_data_1['X_test']) == len(processed_data_2['X_test'])
    
    def test_pipeline_configuration(self):
        """Test pipeline with different configurations."""
        # Test with custom configuration
        config_content = """
numerical_features:
  - age
  - income
categorical_features:
  - gender
  - contract_type
test_size: 0.3
random_state: 42
"""
        config_file = Path(self.temp_dir) / "test_config.yaml"
        config_file.write_text(config_content)
        
        preprocessor = DataPreprocessor(str(config_file))
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        # Check configuration was applied
        assert len(processed_data['X_test']) / len(df) == pytest.approx(0.3, rel=0.1)
    
    def test_pipeline_monitoring(self):
        """Test pipeline monitoring and logging."""
        # Test with monitoring enabled
        from monitoring.logger import setup_logging
        from monitoring.metrics import MetricsCollector
        
        logger = setup_logging()
        metrics_collector = MetricsCollector()
        
        # Run pipeline with monitoring
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        # Check monitoring
        assert logger is not None
        assert metrics_collector is not None
        
        # Test metrics collection
        system_metrics = metrics_collector.collect_system_metrics()
        assert system_metrics is not None

