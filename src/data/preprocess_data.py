"""
Data preprocessing module for customer churn prediction.

This module handles data cleaning, validation, and preprocessing
for the customer churn dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles data preprocessing and cleaning."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load preprocessing configuration."""
        default_config = {
            'missing_value_threshold': 0.3,
            'outlier_method': 'iqr',
            'outlier_threshold': 1.5,
            'test_size': 0.2,
            'random_state': 42,
            'categorical_columns': [
                'gender', 'education', 'marital_status', 'contract_type',
                'internet_service', 'phone_service', 'multiple_lines',
                'online_security', 'online_backup', 'device_protection',
                'tech_support', 'streaming_tv', 'streaming_movies',
                'payment_method', 'paperless_billing'
            ],
            'numerical_columns': [
                'age', 'income', 'tenure_months', 'monthly_charges',
                'total_charges', 'calls_made', 'calls_duration',
                'data_usage_gb', 'support_tickets', 'last_interaction_days'
            ]
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                default_config.update(config)
        
        return default_config
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from file.
        
        Args:
            file_path: Path to data file
            
        Returns:
            Loaded DataFrame
        """
        logger.info(f"Loading data from {file_path}")
        
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith('.parquet'):
            df = pd.read_parquet(file_path)
        else:
            raise ValueError("Unsupported file format")
        
        logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
        return df
    
    def validate_data(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate data quality and return validation report.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Validation report dictionary
        """
        logger.info("Validating data quality...")
        
        report = {
            'total_records': len(df),
            'total_columns': len(df.columns),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'duplicate_records': df.duplicated().sum(),
            'data_types': df.dtypes.to_dict(),
            'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,  # MB
        }
        
        # Check for high missing value columns
        high_missing = [
            col for col, pct in report['missing_percentage'].items()
            if pct > self.config['missing_value_threshold'] * 100
        ]
        report['high_missing_columns'] = high_missing
        
        # Check target variable distribution
        if 'churn' in df.columns:
            churn_dist = df['churn'].value_counts(normalize=True)
            report['churn_distribution'] = churn_dist.to_dict()
            report['class_imbalance'] = abs(churn_dist[0] - churn_dist[1]) > 0.3
        
        logger.info(f"Validation completed. Found {len(high_missing)} columns with high missing values")
        return report
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the dataset by handling missing values and outliers.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Starting data cleaning...")
        df_clean = df.copy()
        
        # Handle missing values
        df_clean = self._handle_missing_values(df_clean)
        
        # Handle outliers
        df_clean = self._handle_outliers(df_clean)
        
        # Remove duplicates
        initial_count = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        removed_duplicates = initial_count - len(df_clean)
        
        if removed_duplicates > 0:
            logger.info(f"Removed {removed_duplicates} duplicate records")
        
        logger.info(f"Data cleaning completed. Final dataset: {len(df_clean)} records")
        return df_clean
    
    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values in the dataset."""
        logger.info("Handling missing values...")
        
        for column in df.columns:
            missing_pct = df[column].isnull().sum() / len(df)
            
            if missing_pct > self.config['missing_value_threshold']:
                # Drop columns with too many missing values
                logger.warning(f"Dropping column '{column}' due to high missing values ({missing_pct:.1%})")
                df = df.drop(columns=[column])
            elif missing_pct > 0:
                # Fill missing values
                if df[column].dtype in ['object', 'category']:
                    # Categorical: fill with mode
                    mode_value = df[column].mode()[0] if not df[column].mode().empty else 'Unknown'
                    df[column] = df[column].fillna(mode_value)
                else:
                    # Numerical: fill with median
                    median_value = df[column].median()
                    df[column] = df[column].fillna(median_value)
                
                logger.info(f"Filled {df[column].isnull().sum()} missing values in '{column}'")
        
        return df
    
    def _handle_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle outliers in numerical columns."""
        logger.info("Handling outliers...")
        
        numerical_cols = [col for col in df.columns if df[col].dtype in ['int64', 'float64']]
        
        for column in numerical_cols:
            if column in ['customer_id', 'churn']:  # Skip ID and target columns
                continue
                
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - self.config['outlier_threshold'] * IQR
            upper_bound = Q3 + self.config['outlier_threshold'] * IQR
            
            outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
            outlier_count = outliers.sum()
            
            if outlier_count > 0:
                # Cap outliers instead of removing them
                df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
                df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])
                
                logger.info(f"Capped {outlier_count} outliers in '{column}'")
        
        return df
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical features using label encoding.
        
        Args:
            df: DataFrame with categorical features
            fit: Whether to fit encoders or use existing ones
            
        Returns:
            DataFrame with encoded features
        """
        logger.info("Encoding categorical features...")
        df_encoded = df.copy()
        
        categorical_cols = [col for col in df.columns if col in self.config['categorical_columns']]
        
        for column in categorical_cols:
            if column in df_encoded.columns:
                if fit:
                    encoder = LabelEncoder()
                    df_encoded[column] = encoder.fit_transform(df_encoded[column].astype(str))
                    self.label_encoders[column] = encoder
                else:
                    if column in self.label_encoders:
                        # Handle unseen categories
                        unique_values = df_encoded[column].unique()
                        encoder = self.label_encoders[column]
                        known_values = encoder.classes_
                        
                        # Map unknown values to a default category
                        for value in unique_values:
                            if value not in known_values:
                                df_encoded[column] = df_encoded[column].replace(value, known_values[0])
                        
                        df_encoded[column] = encoder.transform(df_encoded[column].astype(str))
                    else:
                        logger.warning(f"No encoder found for column '{column}'")
        
        logger.info(f"Encoded {len(categorical_cols)} categorical features")
        return df_encoded
    
    def scale_numerical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler.
        
        Args:
            df: DataFrame with numerical features
            fit: Whether to fit scaler or use existing one
            
        Returns:
            DataFrame with scaled features
        """
        logger.info("Scaling numerical features...")
        df_scaled = df.copy()
        
        numerical_cols = [col for col in df.columns if col in self.config['numerical_columns']]
        
        if numerical_cols:
            if fit:
                df_scaled[numerical_cols] = self.scaler.fit_transform(df_scaled[numerical_cols])
            else:
                df_scaled[numerical_cols] = self.scaler.transform(df_scaled[numerical_cols])
        
        logger.info(f"Scaled {len(numerical_cols)} numerical features")
        return df_scaled
    
    def split_data(self, df: pd.DataFrame, target_column: str = 'churn') -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into training and testing sets.
        
        Args:
            df: Preprocessed DataFrame
            target_column: Name of target column
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info("Splitting data into train and test sets...")
        
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in DataFrame")
        
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.config['test_size'],
            random_state=self.config['random_state'],
            stratify=y
        )
        
        logger.info(f"Data split completed. Train: {len(X_train)}, Test: {len(X_test)}")
        return X_train, X_test, y_train, y_test
    
    def preprocess_pipeline(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Run complete preprocessing pipeline.
        
        Args:
            df: Raw DataFrame
            
        Returns:
            Dictionary with preprocessed data and metadata
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Validate data
        validation_report = self.validate_data(df)
        
        # Clean data
        df_clean = self.clean_data(df)
        
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df_clean, fit=True)
        
        # Scale numerical features
        df_scaled = self.scale_numerical_features(df_encoded, fit=True)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(df_scaled)
        
        result = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'validation_report': validation_report,
            'preprocessing_metadata': {
                'label_encoders': self.label_encoders,
                'scaler': self.scaler,
                'feature_columns': list(X_train.columns),
                'target_column': 'churn'
            }
        }
        
        logger.info("Preprocessing pipeline completed successfully")
        return result
    
    def save_preprocessed_data(self, data: Dict[str, any], output_dir: str = "data/processed"):
        """Save preprocessed data and metadata."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save train/test data
        data['X_train'].to_csv(output_path / 'X_train.csv', index=False)
        data['X_test'].to_csv(output_path / 'X_test.csv', index=False)
        data['y_train'].to_csv(output_path / 'y_train.csv', index=False)
        data['y_test'].to_csv(output_path / 'y_test.csv', index=False)
        
        # Save metadata
        import pickle
        with open(output_path / 'preprocessing_metadata.pkl', 'wb') as f:
            pickle.dump(data['preprocessing_metadata'], f)
        
        # Save validation report
        import json
        with open(output_path / 'validation_report.json', 'w') as f:
            json.dump(data['validation_report'], f, indent=2, default=str)
        
        logger.info(f"Preprocessed data saved to {output_path}")


def main():
    """Main function to run data preprocessing."""
    # Load raw data
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data('data/raw/raw_customer_data.csv')
    
    # Run preprocessing pipeline
    processed_data = preprocessor.preprocess_pipeline(df)
    
    # Save preprocessed data
    preprocessor.save_preprocessed_data(processed_data)
    
    logger.info("Data preprocessing completed successfully")


if __name__ == "__main__":
    main()

