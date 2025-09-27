"""
Unit tests for data collection module.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from data.collect_data import DataCollector


class TestDataCollector:
    """Test cases for DataCollector class."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.collector = DataCollector()
    
    def test_init(self):
        """Test DataCollector initialization."""
        assert self.collector.data_dir == Path("data/raw")
        assert self.collector.data_dir.exists()
    
    def test_generate_synthetic_data(self):
        """Test synthetic data generation."""
        n_samples = 100
        df = self.collector.generate_synthetic_data(n_samples)
        
        # Check basic structure
        assert len(df) == n_samples
        assert 'customer_id' in df.columns
        assert 'churn' in df.columns
        
        # Check data types
        assert df['age'].dtype in ['int64', 'int32']
        assert df['income'].dtype in ['float64', 'int64']
        assert df['churn'].dtype in ['int64', 'int32']
        
        # Check churn is binary
        assert set(df['churn'].unique()).issubset({0, 1})
        
        # Check no missing values in key columns
        assert not df['customer_id'].isnull().any()
        assert not df['churn'].isnull().any()
    
    def test_generate_synthetic_data_columns(self):
        """Test that all expected columns are present."""
        df = self.collector.generate_synthetic_data(10)
        
        expected_columns = [
            'customer_id', 'age', 'gender', 'education', 'marital_status',
            'income', 'tenure_months', 'contract_type', 'internet_service',
            'phone_service', 'multiple_lines', 'online_security',
            'online_backup', 'device_protection', 'tech_support',
            'streaming_tv', 'streaming_movies', 'payment_method',
            'paperless_billing', 'monthly_charges', 'total_charges',
            'calls_made', 'calls_duration', 'data_usage_gb',
            'support_tickets', 'last_interaction_days', 'churn', 'created_at'
        ]
        
        for col in expected_columns:
            assert col in df.columns, f"Column {col} not found"
    
    def test_calculate_churn_probability(self):
        """Test churn probability calculation."""
        # Create test dataframe
        df = pd.DataFrame({
            'contract_type': ['Month-to-month', 'One year', 'Two year'],
            'payment_method': ['Electronic check', 'Credit card', 'Bank transfer'],
            'internet_service': ['No', 'DSL', 'Fiber optic'],
            'support_tickets': [5, 1, 2],
            'tenure_months': [6, 24, 36],
            'monthly_charges': [90, 65, 45]
        })
        
        prob = self.collector._calculate_churn_probability(df)
        
        # Check probability is between 0 and 1
        assert np.all(prob >= 0)
        assert np.all(prob <= 1)
        
        # Check that month-to-month has higher probability
        assert prob[0] > prob[1]  # Month-to-month vs One year
        assert prob[0] > prob[2]  # Month-to-month vs Two year
    
    def test_save_data_csv(self):
        """Test saving data to CSV."""
        df = pd.DataFrame({'col1': [1, 2, 3], 'col2': ['a', 'b', 'c']})
        filename = 'test_data.csv'
        
        file_path = self.collector.save_data(df, filename)
        
        # Check file was created
        assert Path(file_path).exists()
        
        # Check file content
        loaded_df = pd.read_csv(file_path)
        pd.testing.assert_frame_equal(df, loaded_df)
        
        # Cleanup
        Path(file_path).unlink()
    
    def test_save_data_parquet(self):
        """Test saving data to Parquet."""
        df = pd.DataFrame({'col1': [1, 2, 3], 'col2': ['a', 'b', 'c']})
        filename = 'test_data.parquet'
        
        file_path = self.collector.save_data(df, filename)
        
        # Check file was created
        assert Path(file_path).exists()
        
        # Check file content
        loaded_df = pd.read_parquet(file_path)
        pd.testing.assert_frame_equal(df, loaded_df)
        
        # Cleanup
        Path(file_path).unlink()
    
    def test_save_data_unsupported_format(self):
        """Test saving data with unsupported format."""
        df = pd.DataFrame({'col1': [1, 2, 3]})
        filename = 'test_data.txt'
        
        with pytest.raises(ValueError, match="Unsupported file format"):
            self.collector.save_data(df, filename)
    
    @patch('requests.get')
    def test_collect_from_api_success(self, mock_get):
        """Test successful API data collection."""
        # Mock API response
        mock_response = MagicMock()
        mock_response.json.return_value = [
            {'id': 1, 'name': 'test1'},
            {'id': 2, 'name': 'test2'}
        ]
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        df = self.collector.collect_from_api('http://test-api.com/data')
        
        assert len(df) == 2
        assert 'id' in df.columns
        assert 'name' in df.columns
        mock_get.assert_called_once()
    
    @patch('requests.get')
    def test_collect_from_api_failure(self, mock_get):
        """Test API data collection failure."""
        mock_get.side_effect = Exception("API Error")
        
        with pytest.raises(Exception, match="API Error"):
            self.collector.collect_from_api('http://test-api.com/data')
    
    def test_collect_from_csv_file_not_found(self):
        """Test CSV collection with non-existent file."""
        with pytest.raises(FileNotFoundError):
            self.collector.collect_from_csv('non_existent_file.csv')
    
    def test_collect_all_data(self):
        """Test collecting data from all sources."""
        with patch.object(self.collector, 'generate_synthetic_data') as mock_generate:
            mock_df = pd.DataFrame({'col1': [1, 2, 3]})
            mock_generate.return_value = mock_df
            
            with patch.object(self.collector, 'save_data') as mock_save:
                mock_save.return_value = 'test_path.csv'
                
                result = self.collector.collect_all_data()
                
                assert 'synthetic' in result
                assert len(result) == 1
                mock_generate.assert_called_once()
                mock_save.assert_called_once()
    
    def test_data_quality_checks(self):
        """Test data quality in generated synthetic data."""
        df = self.collector.generate_synthetic_data(1000)
        
        # Check no duplicate customer IDs
        assert df['customer_id'].nunique() == len(df)
        
        # Check age range
        assert df['age'].min() >= 18
        assert df['age'].max() <= 100
        
        # Check income is positive
        assert df['income'].min() > 0
        
        # Check tenure is non-negative
        assert df['tenure_months'].min() >= 0
        
        # Check charges are non-negative
        assert df['monthly_charges'].min() >= 0
        assert df['total_charges'].min() >= 0
        
        # Check categorical values are valid
        valid_genders = {'Male', 'Female'}
        assert set(df['gender'].unique()).issubset(valid_genders)
        
        valid_contracts = {'Month-to-month', 'One year', 'Two year'}
        assert set(df['contract_type'].unique()).issubset(valid_contracts)
    
    def test_churn_distribution(self):
        """Test that churn distribution is reasonable."""
        df = self.collector.generate_synthetic_data(1000)
        
        churn_rate = df['churn'].mean()
        
        # Churn rate should be between 10% and 50% for realistic data
        assert 0.1 <= churn_rate <= 0.5
        
        # Should have both churned and non-churned customers
        assert df['churn'].sum() > 0
        assert (df['churn'] == 0).sum() > 0
