"""
Pytest configuration and fixtures for the MLOps project.

This module provides shared fixtures and configuration for all tests.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    return pd.DataFrame({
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


@pytest.fixture
def sample_customer_data():
    """Create sample customer data for API testing."""
    return {
        "customer_id": "CUST_001",
        "age": 45,
        "gender": "Male",
        "education": "Bachelor",
        "marital_status": "Married",
        "income": 75000.0,
        "tenure_months": 24,
        "contract_type": "One year",
        "internet_service": "Fiber optic",
        "phone_service": "Yes",
        "multiple_lines": "Yes",
        "online_security": "Yes",
        "online_backup": "No",
        "device_protection": "Yes",
        "tech_support": "No",
        "streaming_tv": "Yes",
        "streaming_movies": "Yes",
        "payment_method": "Credit card",
        "paperless_billing": "Yes",
        "monthly_charges": 85.0,
        "total_charges": 2040.0,
        "calls_made": 45,
        "calls_duration": 180.5,
        "data_usage_gb": 25.5,
        "support_tickets": 2,
        "last_interaction_days": 15
    }


@pytest.fixture
def mock_model():
    """Create a mock model for testing."""
    from unittest.mock import MagicMock
    
    model = MagicMock()
    model.predict.return_value = np.array([0, 1, 0, 1, 0])
    model.predict_proba.return_value = np.array([[0.7, 0.3], [0.2, 0.8], [0.6, 0.4], [0.1, 0.9], [0.8, 0.2]])
    return model


@pytest.fixture
def mock_mlflow():
    """Mock MLflow for testing."""
    from unittest.mock import patch
    
    with patch('mlflow.set_experiment'), \
         patch('mlflow.start_run'), \
         patch('mlflow.log_params'), \
         patch('mlflow.log_metrics'), \
         patch('mlflow.sklearn.log_model'):
        yield


@pytest.fixture
def mock_optuna():
    """Mock Optuna for testing."""
    from unittest.mock import patch, MagicMock
    
    mock_study = MagicMock()
    mock_study.best_params = {'C': 1.0, 'penalty': 'l2'}
    mock_study.best_value = 0.85
    
    with patch('optuna.create_study', return_value=mock_study):
        yield


@pytest.fixture
def test_config():
    """Create test configuration."""
    return {
        'numerical_features': ['age', 'income', 'tenure_months', 'monthly_charges'],
        'categorical_features': ['gender', 'education', 'marital_status', 'contract_type'],
        'target_feature': 'churn',
        'test_size': 0.2,
        'random_state': 42,
        'cv_folds': 3,
        'scoring': 'accuracy'
    }


@pytest.fixture
def test_data_with_missing():
    """Create test data with missing values."""
    data = pd.DataFrame({
        'customer_id': ['CUST_001', 'CUST_002', 'CUST_003', 'CUST_004'],
        'age': [25, np.nan, 45, 55],
        'gender': ['Male', 'Female', np.nan, 'Female'],
        'income': [50000, 75000, np.nan, 125000],
        'tenure_months': [12, 24, 36, 48],
        'contract_type': ['Month-to-month', 'One year', 'Two year', 'Month-to-month'],
        'monthly_charges': [50, 75, 100, 125],
        'churn': [0, 1, 0, 1]
    })
    return data


@pytest.fixture
def test_data_with_outliers():
    """Create test data with outliers."""
    data = pd.DataFrame({
        'customer_id': ['CUST_001', 'CUST_002', 'CUST_003', 'CUST_004'],
        'age': [25, 35, 45, 55],
        'gender': ['Male', 'Female', 'Male', 'Female'],
        'income': [50000, 75000, 100000, 125000],
        'tenure_months': [12, 24, 36, 48],
        'contract_type': ['Month-to-month', 'One year', 'Two year', 'Month-to-month'],
        'monthly_charges': [50, 75, 100, 1000],  # Outlier
        'churn': [0, 1, 0, 1]
    })
    return data


@pytest.fixture
def test_data_imbalanced():
    """Create imbalanced test data."""
    data = pd.DataFrame({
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
        'churn': np.random.choice([0, 1], 100, p=[0.9, 0.1])  # 90% class 0, 10% class 1
    })
    return data


@pytest.fixture
def test_data_small():
    """Create small test data for quick tests."""
    return pd.DataFrame({
        'customer_id': ['CUST_001', 'CUST_002', 'CUST_003'],
        'age': [25, 35, 45],
        'gender': ['Male', 'Female', 'Male'],
        'education': ['Bachelor', 'Master', 'PhD'],
        'marital_status': ['Single', 'Married', 'Divorced'],
        'income': [50000, 75000, 100000],
        'tenure_months': [12, 24, 36],
        'contract_type': ['Month-to-month', 'One year', 'Two year'],
        'internet_service': ['DSL', 'Fiber optic', 'No'],
        'phone_service': ['Yes', 'No', 'Yes'],
        'multiple_lines': ['Yes', 'No', 'Yes'],
        'online_security': ['Yes', 'No', 'Yes'],
        'online_backup': ['No', 'Yes', 'No'],
        'device_protection': ['Yes', 'No', 'Yes'],
        'tech_support': ['No', 'Yes', 'No'],
        'streaming_tv': ['Yes', 'No', 'Yes'],
        'streaming_movies': ['Yes', 'No', 'Yes'],
        'payment_method': ['Credit card', 'Electronic check', 'Bank transfer'],
        'paperless_billing': ['Yes', 'No', 'Yes'],
        'monthly_charges': [50, 75, 100],
        'total_charges': [600, 1800, 3600],
        'calls_made': [20, 40, 60],
        'calls_duration': [100, 200, 300],
        'data_usage_gb': [10, 20, 30],
        'support_tickets': [1, 2, 3],
        'last_interaction_days': [5, 10, 15],
        'churn': [0, 1, 0]
    })


# Pytest configuration
def pytest_configure(config):
    """Configure pytest."""
    config.addinivalue_line("markers", "unit: Unit tests")
    config.addinivalue_line("markers", "integration: Integration tests")
    config.addinivalue_line("markers", "slow: Slow tests")
    config.addinivalue_line("markers", "api: API tests")
    config.addinivalue_line("markers", "model: Model tests")
    config.addinivalue_line("markers", "data: Data tests")
    config.addinivalue_line("markers", "features: Feature engineering tests")


def pytest_collection_modifyitems(config, items):
    """Modify test collection."""
    for item in items:
        # Add markers based on test path
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        
        # Add markers based on test name
        if "test_api" in item.name:
            item.add_marker(pytest.mark.api)
        elif "test_model" in item.name:
            item.add_marker(pytest.mark.model)
        elif "test_data" in item.name:
            item.add_marker(pytest.mark.data)
        elif "test_feature" in item.name:
            item.add_marker(pytest.mark.features)
        
        # Add slow marker for long-running tests
        if "test_performance" in item.name or "test_large" in item.name:
            item.add_marker(pytest.mark.slow)
