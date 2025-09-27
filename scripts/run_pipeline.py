#!/usr/bin/env python3
"""
Complete MLOps Pipeline Runner

This script runs the complete MLOps pipeline including:
1. Data collection and preprocessing
2. Feature engineering
3. Model training and evaluation
4. Model deployment
5. Monitoring setup
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Optional

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.collect_data import DataCollector
from data.preprocess_data import DataPreprocessor
from features.build_features import FeatureEngineer
from models.train_model import ModelTrainer
from models.evaluate_model import ModelEvaluator
from monitoring.logger import setup_logging
from monitoring.metrics import MetricsCollector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLOPsPipeline:
    """Complete MLOps pipeline runner."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.logger = setup_logging(config_path)
        self.metrics_collector = MetricsCollector()
        
    def run_data_pipeline(self) -> bool:
        """Run data collection and preprocessing pipeline."""
        try:
            logger.info("Starting data pipeline...")
            
            # Data collection
            collector = DataCollector()
            all_data = collector.collect_all_data()
            
            # Data preprocessing
            preprocessor = DataPreprocessor()
            df = preprocessor.load_data('data/raw/raw_customer_data.csv')
            processed_data = preprocessor.preprocess_pipeline(df)
            preprocessor.save_preprocessed_data(processed_data)
            
            logger.info("Data pipeline completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Data pipeline failed: {e}")
            return False
    
    def run_feature_engineering(self) -> bool:
        """Run feature engineering pipeline."""
        try:
            logger.info("Starting feature engineering...")
            
            # Load preprocessed data
            X_train = preprocessor.load_data('data/processed/X_train.csv')
            X_test = preprocessor.load_data('data/processed/X_test.csv')
            y_train = preprocessor.load_data('data/processed/y_train.csv').squeeze()
            y_test = preprocessor.load_data('data/processed/y_test.csv').squeeze()
            
            # Feature engineering
            feature_engineer = FeatureEngineer()
            
            # Train features
            train_features = feature_engineer.build_feature_pipeline(
                pd.concat([X_train, y_train], axis=1), 
                target_col='churn', 
                fit=True
            )
            
            # Test features
            test_features = feature_engineer.build_feature_pipeline(
                pd.concat([X_test, y_test], axis=1), 
                target_col='churn', 
                fit=False
            )
            
            # Save features
            feature_engineer.save_features(train_features)
            test_features['X'].to_csv('data/processed/X_test_engineered.csv', index=False)
            test_features['y'].to_csv('data/processed/y_test_engineered.csv', index=False)
            
            logger.info("Feature engineering completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Feature engineering failed: {e}")
            return False
    
    def run_model_training(self) -> bool:
        """Run model training pipeline."""
        try:
            logger.info("Starting model training...")
            
            trainer = ModelTrainer()
            trainer.run_training_pipeline(
                X_path='data/processed/engineered_features.csv',
                y_path='data/processed/target.csv',
                output_dir='models'
            )
            
            logger.info("Model training completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
            return False
    
    def run_model_evaluation(self) -> bool:
        """Run model evaluation pipeline."""
        try:
            logger.info("Starting model evaluation...")
            
            evaluator = ModelEvaluator()
            
            # Load test data
            X_test = evaluator.load_data('data/processed/X_test_engineered.csv', 'data/processed/y_test_engineered.csv')
            y_test = evaluator.load_data('data/processed/y_test_engineered.csv')
            
            # Load model
            model = evaluator.load_model('models/best_model.pkl')
            
            # Load feature names
            with open('data/processed/feature_metadata.pkl', 'rb') as f:
                import pickle
                metadata = pickle.load(f)
                feature_names = metadata['feature_names']
            
            # Run evaluation
            results = evaluator.evaluate_model_comprehensive(
                model, X_test, y_test, feature_names, "Best_Model"
            )
            
            logger.info("Model evaluation completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Model evaluation failed: {e}")
            return False
    
    def run_monitoring_setup(self) -> bool:
        """Run monitoring setup."""
        try:
            logger.info("Starting monitoring setup...")
            
            # Start metrics server
            self.metrics_collector.start_metrics_server(port=8001)
            
            # Collect system metrics
            system_metrics = self.metrics_collector.collect_system_metrics()
            
            # Save metrics
            self.metrics_collector.save_metrics()
            
            logger.info("Monitoring setup completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Monitoring setup failed: {e}")
            return False
    
    def run_complete_pipeline(self) -> bool:
        """Run the complete MLOps pipeline."""
        try:
            logger.info("Starting complete MLOps pipeline...")
            
            # Run all pipeline steps
            steps = [
                ("Data Pipeline", self.run_data_pipeline),
                ("Feature Engineering", self.run_feature_engineering),
                ("Model Training", self.run_model_training),
                ("Model Evaluation", self.run_model_evaluation),
                ("Monitoring Setup", self.run_monitoring_setup)
            ]
            
            for step_name, step_func in steps:
                logger.info(f"Running {step_name}...")
                if not step_func():
                    logger.error(f"{step_name} failed. Stopping pipeline.")
                    return False
                logger.info(f"{step_name} completed successfully")
            
            logger.info("Complete MLOps pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Complete pipeline failed: {e}")
            return False


def main():
    """Main function to run the MLOps pipeline."""
    parser = argparse.ArgumentParser(description="Run MLOps pipeline")
    parser.add_argument(
        "--step",
        choices=["data", "features", "training", "evaluation", "monitoring", "all"],
        default="all",
        help="Pipeline step to run"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Path to configuration file"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Create pipeline runner
    pipeline = MLOPsPipeline(config_path=args.config)
    
    # Run selected step
    if args.step == "data":
        success = pipeline.run_data_pipeline()
    elif args.step == "features":
        success = pipeline.run_feature_engineering()
    elif args.step == "training":
        success = pipeline.run_model_training()
    elif args.step == "evaluation":
        success = pipeline.run_model_evaluation()
    elif args.step == "monitoring":
        success = pipeline.run_monitoring_setup()
    elif args.step == "all":
        success = pipeline.run_complete_pipeline()
    else:
        logger.error(f"Unknown step: {args.step}")
        success = False
    
    if success:
        logger.info("Pipeline completed successfully!")
        sys.exit(0)
    else:
        logger.error("Pipeline failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()

