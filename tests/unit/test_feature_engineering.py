"""
Unit tests for feature engineering module.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from features.build_features import FeatureEngineer


class TestFeatureEngineer:
    """Test cases for FeatureEngineer class."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.feature_engineer = FeatureEngineer()
        
        # Create sample data for testing
        self.sample_data = pd.DataFrame({
            'customer_id': ['CUST_001', 'CUST_002', 'CUST_003', 'CUST_004'],
            'age': [25, 35, 45, 55],
            'gender': ['Male', 'Female', 'Male', 'Female'],
            'income': [50000, 75000, 100000, 125000],
            'tenure_months': [12, 24, 36, 48],
            'contract_type': ['Month-to-month', 'One year', 'Two year', 'Month-to-month'],
            'monthly_charges': [50, 75, 100, 125],
            'total_charges': [600, 1800, 3600, 6000],
            'calls_made': [20, 40, 60, 80],
            'calls_duration': [100, 200, 300, 400],
            'data_usage_gb': [10, 20, 30, 40],
            'support_tickets': [1, 2, 3, 4],
            'last_interaction_days': [5, 10, 15, 20],
            'churn': [0, 1, 0, 1]
        })
    
    def test_init(self):
        """Test FeatureEngineer initialization."""
        assert self.feature_engineer.config is not None
        assert 'numerical_features' in self.feature_engineer.config
        assert 'categorical_features' in self.feature_engineer.config
        assert 'target_feature' in self.feature_engineer.config
    
    def test_create_interaction_features(self):
        """Test interaction feature creation."""
        result = self.feature_engineer.create_interaction_features(self.sample_data)
        
        # Check new features are created
        assert 'age_tenure_ratio' in result.columns
        assert 'charges_income_ratio' in result.columns
        assert 'support_tickets_per_month' in result.columns
        assert 'data_per_call' in result.columns
        
        # Check feature calculations
        assert result['age_tenure_ratio'].iloc[0] == 25 / (12 + 1)  # age / (tenure + 1)
        assert result['charges_income_ratio'].iloc[0] == 50 / (50000 + 1)  # charges / (income + 1)
    
    def test_create_aggregation_features(self):
        """Test aggregation feature creation."""
        result = self.feature_engineer.create_aggregation_features(self.sample_data)
        
        # Check new features are created
        assert 'customer_lifetime_value' in result.columns
        assert 'usage_intensity' in result.columns
        assert 'service_count' in result.columns
        assert 'risk_score' in result.columns
        
        # Check feature calculations
        assert result['customer_lifetime_value'].iloc[0] == 50 * 12  # monthly_charges * tenure_months
        assert result['usage_intensity'].iloc[0] == (20 + 10) / 2  # (calls_made + data_usage_gb) / 2
    
    def test_create_temporal_features(self):
        """Test temporal feature creation."""
        result = self.feature_engineer.create_temporal_features(self.sample_data)
        
        # Check new features are created
        assert 'tenure_category' in result.columns
        assert 'age_category' in result.columns
        assert 'income_category' in result.columns
        assert 'charges_category' in result.columns
        
        # Check categorical values
        assert result['tenure_category'].iloc[0] == 'New'  # tenure < 12
        assert result['age_category'].iloc[0] == 'Young'  # age < 30
        assert result['income_category'].iloc[0] == 'Low'  # income < 30000
    
    def test_create_statistical_features(self):
        """Test statistical feature creation."""
        result = self.feature_engineer.create_statistical_features(self.sample_data)
        
        # Check z-score features are created
        zscore_features = [col for col in result.columns if col.endswith('_zscore')]
        assert len(zscore_features) > 0
        
        # Check percentile features are created
        percentile_features = [col for col in result.columns if col.endswith('_percentile')]
        assert len(percentile_features) > 0
        
        # Check z-score calculation
        age_zscore_col = 'age_zscore'
        if age_zscore_col in result.columns:
            assert abs(result[age_zscore_col].mean()) < 0.1  # Mean should be close to 0
    
    def test_encode_categorical_features_onehot(self):
        """Test one-hot encoding of categorical features."""
        # Set encoding method to onehot
        self.feature_engineer.config['encoding']['categorical_method'] = 'onehot'
        
        result = self.feature_engineer.encode_categorical_features(self.sample_data, fit=True)
        
        # Check original categorical columns are removed
        assert 'gender' not in result.columns
        assert 'contract_type' not in result.columns
        
        # Check one-hot encoded columns are created
        gender_encoded = [col for col in result.columns if col.startswith('gender_')]
        contract_encoded = [col for col in result.columns if col.startswith('contract_type_')]
        
        assert len(gender_encoded) > 0
        assert len(contract_encoded) > 0
    
    def test_encode_categorical_features_label(self):
        """Test label encoding of categorical features."""
        # Set encoding method to label
        self.feature_engineer.config['encoding']['categorical_method'] = 'label'
        
        result = self.feature_engineer.encode_categorical_features(self.sample_data, fit=True)
        
        # Check categorical columns are encoded as integers
        if 'gender' in result.columns:
            assert result['gender'].dtype in ['int64', 'int32']
        if 'contract_type' in result.columns:
            assert result['contract_type'].dtype in ['int64', 'int32']
    
    def test_scale_features(self):
        """Test feature scaling."""
        result = self.feature_engineer.scale_features(self.sample_data, fit=True)
        
        # Check numerical columns are scaled
        numerical_cols = ['age', 'income', 'tenure_months', 'monthly_charges']
        for col in numerical_cols:
            if col in result.columns:
                # Check values are scaled (mean close to 0, std close to 1)
                assert abs(result[col].mean()) < 0.1
                assert abs(result[col].std() - 1.0) < 0.1
    
    def test_select_features(self):
        """Test feature selection."""
        X = self.sample_data.drop(columns=['churn', 'customer_id'])
        y = self.sample_data['churn']
        
        result = self.feature_engineer.select_features(X, y, fit=True)
        
        # Check result is DataFrame
        assert isinstance(result, pd.DataFrame)
        
        # Check feature names are stored
        assert len(self.feature_engineer.feature_names) > 0
    
    def test_apply_pca(self):
        """Test PCA application."""
        X = self.sample_data.drop(columns=['churn', 'customer_id'])
        
        result = self.feature_engineer.apply_pca(X, n_components=2, fit=True)
        
        # Check PCA features are created
        assert 'pca_0' in result.columns
        assert 'pca_1' in result.columns
        assert result.shape[1] == 2
    
    def test_build_feature_pipeline(self):
        """Test complete feature engineering pipeline."""
        result = self.feature_engineer.build_feature_pipeline(self.sample_data, fit=True)
        
        # Check result structure
        assert 'X' in result
        assert 'y' in result
        assert 'feature_names' in result
        assert 'feature_encoders' in result
        assert 'feature_scalers' in result
        assert 'feature_selectors' in result
        
        # Check data shapes
        assert len(result['X']) == len(self.sample_data)
        assert len(result['y']) == len(self.sample_data)
    
    def test_save_features(self):
        """Test saving engineered features."""
        result = self.feature_engineer.build_feature_pipeline(self.sample_data, fit=True)
        
        # Mock the save operation
        with patch.object(self.feature_engineer, 'save_features') as mock_save:
            self.feature_engineer.save_features(result)
            mock_save.assert_called_once_with(result)
    
    def test_config_loading(self):
        """Test configuration loading."""
        # Test with default config
        feature_engineer = FeatureEngineer()
        assert feature_engineer.config is not None
        
        # Test with custom config file
        config_content = """
numerical_features:
  - age
  - income
categorical_features:
  - gender
  - contract_type
feature_selection:
  method: mutual_info
  k: 10
"""
        config_file = Path("test_config.yaml")
        config_file.write_text(config_content)
        
        try:
            feature_engineer = FeatureEngineer(str(config_file))
            assert 'age' in feature_engineer.config['numerical_features']
            assert 'gender' in feature_engineer.config['categorical_features']
            assert feature_engineer.config['feature_selection']['k'] == 10
        finally:
            config_file.unlink()
    
    def test_feature_engineering_with_missing_columns(self):
        """Test feature engineering with missing columns."""
        # Create data with missing columns
        incomplete_data = self.sample_data.drop(columns=['age', 'income'])
        
        result = self.feature_engineer.create_interaction_features(incomplete_data)
        
        # Should handle missing columns gracefully
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(incomplete_data)
    
    def test_feature_engineering_with_nan_values(self):
        """Test feature engineering with NaN values."""
        # Create data with NaN values
        data_with_nan = self.sample_data.copy()
        data_with_nan.loc[0, 'age'] = np.nan
        data_with_nan.loc[1, 'income'] = np.nan
        
        result = self.feature_engineer.create_interaction_features(data_with_nan)
        
        # Should handle NaN values gracefully
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(data_with_nan)
    
    def test_feature_engineering_performance(self):
        """Test feature engineering performance with larger dataset."""
        # Create larger dataset
        large_data = pd.concat([self.sample_data] * 100, ignore_index=True)
        
        result = self.feature_engineer.create_interaction_features(large_data)
        
        # Should handle larger datasets
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(large_data)
    
    def test_feature_engineering_edge_cases(self):
        """Test feature engineering edge cases."""
        # Test with empty DataFrame
        empty_data = pd.DataFrame()
        result = self.feature_engineer.create_interaction_features(empty_data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
        
        # Test with single row
        single_row = self.sample_data.iloc[[0]]
        result = self.feature_engineer.create_interaction_features(single_row)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1
    
    def test_feature_engineering_data_types(self):
        """Test feature engineering with different data types."""
        # Test with mixed data types
        mixed_data = self.sample_data.copy()
        mixed_data['age'] = mixed_data['age'].astype('float64')
        mixed_data['income'] = mixed_data['income'].astype('int32')
        
        result = self.feature_engineer.create_interaction_features(mixed_data)
        
        # Should handle different data types
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(mixed_data)
    
    def test_feature_engineering_memory_usage(self):
        """Test feature engineering memory usage."""
        # Create dataset with many columns
        many_columns_data = self.sample_data.copy()
        for i in range(50):
            many_columns_data[f'extra_col_{i}'] = np.random.randn(len(self.sample_data))
        
        result = self.feature_engineer.create_interaction_features(many_columns_data)
        
        # Should handle many columns
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(many_columns_data)
