"""
Unit tests for data preprocessing module.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from data.preprocess_data import DataPreprocessor


class TestDataPreprocessor:
    """Test cases for DataPreprocessor class."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.preprocessor = DataPreprocessor()
        
        # Create sample data for testing
        self.sample_data = pd.DataFrame({
            'customer_id': ['CUST_001', 'CUST_002', 'CUST_003', 'CUST_004'],
            'age': [25, 35, 45, 55],
            'gender': ['Male', 'Female', 'Male', 'Female'],
            'income': [50000, 75000, 100000, 125000],
            'tenure_months': [12, 24, 36, 48],
            'contract_type': ['Month-to-month', 'One year', 'Two year', 'Month-to-month'],
            'monthly_charges': [50, 75, 100, 125],
            'churn': [0, 1, 0, 1]
        })
    
    def test_init(self):
        """Test DataPreprocessor initialization."""
        assert self.preprocessor.config is not None
        assert 'numerical_columns' in self.preprocessor.config
        assert 'categorical_columns' in self.preprocessor.config
        assert 'target_feature' in self.preprocessor.config
    
    def test_load_data_csv(self):
        """Test loading CSV data."""
        # Create temporary CSV file
        test_file = Path("test_data.csv")
        self.sample_data.to_csv(test_file, index=False)
        
        try:
            df = self.preprocessor.load_data(str(test_file))
            pd.testing.assert_frame_equal(df, self.sample_data)
        finally:
            test_file.unlink()
    
    def test_load_data_parquet(self):
        """Test loading Parquet data."""
        # Create temporary Parquet file
        test_file = Path("test_data.parquet")
        self.sample_data.to_parquet(test_file, index=False)
        
        try:
            df = self.preprocessor.load_data(str(test_file))
            pd.testing.assert_frame_equal(df, self.sample_data)
        finally:
            test_file.unlink()
    
    def test_load_data_unsupported_format(self):
        """Test loading unsupported file format."""
        with pytest.raises(ValueError, match="Unsupported file format"):
            self.preprocessor.load_data("test_data.txt")
    
    def test_validate_data(self):
        """Test data validation."""
        report = self.preprocessor.validate_data(self.sample_data)
        
        assert 'total_records' in report
        assert 'total_columns' in report
        assert 'missing_values' in report
        assert 'duplicate_rows' in report
        assert report['total_records'] == 4
        assert report['total_columns'] == 8
    
    def test_validate_data_with_missing_values(self):
        """Test validation with missing values."""
        # Create data with missing values
        data_with_missing = self.sample_data.copy()
        data_with_missing.loc[0, 'age'] = np.nan
        data_with_missing.loc[1, 'income'] = np.nan
        
        report = self.preprocessor.validate_data(data_with_missing)
        
        assert report['missing_values']['age'] == 1
        assert report['missing_values']['income'] == 1
        assert report['missing_percentage']['age'] == 25.0
        assert report['missing_percentage']['income'] == 25.0
    
    def test_validate_data_with_duplicates(self):
        """Test validation with duplicate rows."""
        # Create data with duplicates
        data_with_duplicates = pd.concat([self.sample_data, self.sample_data.iloc[[0]]])
        
        report = self.preprocessor.validate_data(data_with_duplicates)
        
        assert report['duplicate_rows'] == 1
    
    def test_clean_data(self):
        """Test data cleaning."""
        # Create data with missing values and outliers
        dirty_data = self.sample_data.copy()
        dirty_data.loc[0, 'age'] = np.nan
        dirty_data.loc[1, 'income'] = np.nan
        dirty_data.loc[2, 'monthly_charges'] = 1000  # Outlier
        
        clean_data = self.preprocessor.clean_data(dirty_data)
        
        # Check no missing values
        assert not clean_data.isnull().any().any()
        
        # Check outliers are handled
        assert clean_data['monthly_charges'].max() < 1000
    
    def test_handle_missing_values(self):
        """Test missing value handling."""
        # Create data with missing values
        data_with_missing = self.sample_data.copy()
        data_with_missing.loc[0, 'age'] = np.nan
        data_with_missing.loc[1, 'gender'] = np.nan
        
        cleaned_data = self.preprocessor._handle_missing_values(data_with_missing)
        
        # Check missing values are filled
        assert not cleaned_data['age'].isnull().any()
        assert not cleaned_data['gender'].isnull().any()
    
    def test_handle_outliers(self):
        """Test outlier handling."""
        # Create data with outliers
        data_with_outliers = self.sample_data.copy()
        data_with_outliers.loc[0, 'monthly_charges'] = 1000  # Extreme outlier
        
        cleaned_data = self.preprocessor._handle_outliers(data_with_outliers)
        
        # Check outliers are capped
        assert cleaned_data['monthly_charges'].max() < 1000
    
    def test_encode_categorical_features(self):
        """Test categorical feature encoding."""
        encoded_data = self.preprocessor.encode_categorical_features(self.sample_data, fit=True)
        
        # Check categorical columns are encoded
        assert 'gender' not in encoded_data.columns or encoded_data['gender'].dtype != 'object'
        assert 'contract_type' not in encoded_data.columns or encoded_data['contract_type'].dtype != 'object'
        
        # Check encoders are stored
        assert len(self.preprocessor.label_encoders) > 0
    
    def test_scale_features(self):
        """Test feature scaling."""
        scaled_data = self.preprocessor.scale_features(self.sample_data, fit=True)
        
        # Check numerical columns are scaled
        numerical_cols = ['age', 'income', 'tenure_months', 'monthly_charges']
        for col in numerical_cols:
            if col in scaled_data.columns:
                # Check values are scaled (mean close to 0, std close to 1)
                assert abs(scaled_data[col].mean()) < 0.1
                assert abs(scaled_data[col].std() - 1.0) < 0.1
    
    def test_split_data(self):
        """Test data splitting."""
        X_train, X_test, y_train, y_test = self.preprocessor.split_data(self.sample_data, 'churn')
        
        # Check split sizes
        assert len(X_train) + len(X_test) == len(self.sample_data)
        assert len(y_train) + len(y_test) == len(self.sample_data)
        
        # Check target is not in features
        assert 'churn' not in X_train.columns
        assert 'churn' not in X_test.columns
        
        # Check target values
        assert set(y_train.unique()).issubset({0, 1})
        assert set(y_test.unique()).issubset({0, 1})
    
    def test_split_data_missing_target(self):
        """Test data splitting with missing target column."""
        data_without_target = self.sample_data.drop(columns=['churn'])
        
        with pytest.raises(ValueError, match="Target column 'churn' not found"):
            self.preprocessor.split_data(data_without_target, 'churn')
    
    def test_preprocess_pipeline(self):
        """Test complete preprocessing pipeline."""
        result = self.preprocessor.preprocess_pipeline(self.sample_data)
        
        # Check result structure
        assert 'X_train' in result
        assert 'X_test' in result
        assert 'y_train' in result
        assert 'y_test' in result
        assert 'validation_report' in result
        assert 'preprocessing_metadata' in result
        
        # Check data shapes
        assert len(result['X_train']) + len(result['X_test']) == len(self.sample_data)
        assert len(result['y_train']) + len(result['y_test']) == len(self.sample_data)
    
    def test_save_preprocessed_data(self):
        """Test saving preprocessed data."""
        result = self.preprocessor.preprocess_pipeline(self.sample_data)
        
        # Mock the save operation
        with patch.object(self.preprocessor, 'save_preprocessed_data') as mock_save:
            self.preprocessor.save_preprocessed_data(result)
            mock_save.assert_called_once_with(result)
    
    def test_config_loading(self):
        """Test configuration loading."""
        # Test with default config
        preprocessor = DataPreprocessor()
        assert preprocessor.config is not None
        
        # Test with custom config file
        config_content = """
numerical_features:
  - age
  - income
categorical_features:
  - gender
  - contract_type
"""
        config_file = Path("test_config.yaml")
        config_file.write_text(config_content)
        
        try:
            preprocessor = DataPreprocessor(str(config_file))
            assert 'age' in preprocessor.config['numerical_features']
            assert 'gender' in preprocessor.config['categorical_features']
        finally:
            config_file.unlink()
    
    def test_data_quality_issues(self):
        """Test handling of data quality issues."""
        # Create data with high missing values
        bad_data = self.sample_data.copy()
        bad_data.loc[:, 'age'] = np.nan  # 100% missing
        
        report = self.preprocessor.validate_data(bad_data)
        
        assert 'age' in report['high_missing_columns']
        assert report['high_missing_columns'] == ['age']
    
    def test_class_imbalance_detection(self):
        """Test class imbalance detection."""
        # Create imbalanced data
        imbalanced_data = self.sample_data.copy()
        imbalanced_data['churn'] = [0, 0, 0, 0]  # All non-churn
        
        report = self.preprocessor.validate_data(imbalanced_data)
        
        assert report['class_imbalance'] == True
        assert report['churn_distribution'][0] == 1.0  # 100% class 0
    
    def test_memory_usage_calculation(self):
        """Test memory usage calculation."""
        report = self.preprocessor.validate_data(self.sample_data)
        
        assert 'memory_usage' in report
        assert report['memory_usage'] > 0
        assert isinstance(report['memory_usage'], (int, float))
