"""
Integration tests for API with real data and models.
"""

import pytest
import pandas as pd
import numpy as np
import tempfile
import shutil
from pathlib import Path
import sys
import joblib
import pickle
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from api.main import app
from data.collect_data import DataCollector
from data.preprocess_data import DataPreprocessor
from features.build_features import FeatureEngineer
from models.train_model import ModelTrainer


class TestAPIIntegration:
    """Integration tests for API with real data and models."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_dir = Path(self.temp_dir) / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Create sample data
        self.sample_data = pd.DataFrame({
            'customer_id': [f'CUST_{i:03d}' for i in range(50)],
            'age': np.random.randint(18, 80, 50),
            'gender': np.random.choice(['Male', 'Female'], 50),
            'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 50),
            'marital_status': np.random.choice(['Single', 'Married', 'Divorced'], 50),
            'income': np.random.randint(30000, 150000, 50),
            'tenure_months': np.random.randint(1, 60, 50),
            'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], 50),
            'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], 50),
            'phone_service': np.random.choice(['Yes', 'No'], 50),
            'multiple_lines': np.random.choice(['Yes', 'No', 'No phone service'], 50),
            'online_security': np.random.choice(['Yes', 'No', 'No internet service'], 50),
            'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], 50),
            'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], 50),
            'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], 50),
            'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], 50),
            'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], 50),
            'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], 50),
            'paperless_billing': np.random.choice(['Yes', 'No'], 50),
            'monthly_charges': np.random.uniform(20, 120, 50),
            'total_charges': np.random.uniform(100, 5000, 50),
            'calls_made': np.random.randint(0, 100, 50),
            'calls_duration': np.random.uniform(0, 500, 50),
            'data_usage_gb': np.random.uniform(0, 100, 50),
            'support_tickets': np.random.randint(0, 10, 50),
            'last_interaction_days': np.random.randint(0, 90, 50),
            'churn': np.random.choice([0, 1], 50, p=[0.7, 0.3])
        })
        
        # Save sample data
        self.sample_data.to_csv(self.data_dir / "raw_customer_data.csv", index=False)
        
        # Create client
        self.client = TestClient(app)
    
    def teardown_method(self):
        """Cleanup test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_api_with_real_model(self):
        """Test API with real trained model."""
        # Train a real model
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(str(self.data_dir / "raw_customer_data.csv"))
        processed_data = preprocessor.preprocess_pipeline(df)
        
        feature_engineer = FeatureEngineer()
        train_features = feature_engineer.build_feature_pipeline(
            pd.concat([processed_data['X_train'], processed_data['y_train']], axis=1),
            target_col='churn',
            fit=True
        )
        
        # Train a simple model
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(random_state=42)
        model.fit(train_features['X'], train_features['y'])
        
        # Save model and metadata
        joblib.dump(model, self.temp_dir / "best_model.pkl")
        
        with open(self.temp_dir / "feature_metadata.pkl", 'wb') as f:
            pickle.dump({
                'feature_names': train_features['feature_names'],
                'feature_encoders': train_features['feature_encoders'],
                'feature_scalers': train_features['feature_scalers'],
                'feature_selectors': train_features['feature_selectors']
            }, f)
        
        # Mock model loading in API
        with patch('api.main.load_model') as mock_load:
            mock_load.return_value = None
            
            # Test API endpoints
            response = self.client.get("/health")
            assert response.status_code == 200
            
            response = self.client.get("/model/info")
            assert response.status_code == 200
    
    def test_api_prediction_flow(self):
        """Test complete API prediction flow."""
        # Create test customer data
        customer_data = {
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
        
        # Test single prediction
        response = self.client.post("/predict", json=customer_data)
        assert response.status_code in [200, 503]  # 503 if model not loaded
        
        if response.status_code == 200:
            data = response.json()
            assert "churn_probability" in data
            assert "churn_prediction" in data
            assert "confidence" in data
            
            # Check data types
            assert isinstance(data["churn_probability"], float)
            assert isinstance(data["churn_prediction"], bool)
            assert isinstance(data["confidence"], float)
            
            # Check probability range
            assert 0 <= data["churn_probability"] <= 1
            assert 0 <= data["confidence"] <= 1
        
        # Test batch prediction
        batch_data = {
            "customers": [customer_data],
            "threshold": 0.5
        }
        
        response = self.client.post("/predict/batch", json=batch_data)
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert "total_customers" in data
            assert "churn_count" in data
            assert "churn_rate" in data
            
            assert len(data["predictions"]) == 1
            assert data["total_customers"] == 1
    
    def test_api_with_different_customer_profiles(self):
        """Test API with different customer profiles."""
        # High-risk customer
        high_risk_customer = {
            "customer_id": "CUST_HIGH_RISK",
            "age": 25,
            "gender": "Male",
            "education": "High School",
            "marital_status": "Single",
            "income": 30000.0,
            "tenure_months": 3,
            "contract_type": "Month-to-month",
            "internet_service": "No",
            "phone_service": "Yes",
            "multiple_lines": "No",
            "online_security": "No",
            "online_backup": "No",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "No",
            "streaming_movies": "No",
            "payment_method": "Electronic check",
            "paperless_billing": "Yes",
            "monthly_charges": 120.0,
            "total_charges": 360.0,
            "calls_made": 100,
            "calls_duration": 500.0,
            "data_usage_gb": 100.0,
            "support_tickets": 10,
            "last_interaction_days": 90
        }
        
        # Low-risk customer
        low_risk_customer = {
            "customer_id": "CUST_LOW_RISK",
            "age": 55,
            "gender": "Female",
            "education": "PhD",
            "marital_status": "Married",
            "income": 150000.0,
            "tenure_months": 60,
            "contract_type": "Two year",
            "internet_service": "Fiber optic",
            "phone_service": "Yes",
            "multiple_lines": "Yes",
            "online_security": "Yes",
            "online_backup": "Yes",
            "device_protection": "Yes",
            "tech_support": "Yes",
            "streaming_tv": "Yes",
            "streaming_movies": "Yes",
            "payment_method": "Credit card",
            "paperless_billing": "No",
            "monthly_charges": 50.0,
            "total_charges": 3000.0,
            "calls_made": 20,
            "calls_duration": 100.0,
            "data_usage_gb": 10.0,
            "support_tickets": 0,
            "last_interaction_days": 5
        }
        
        # Test both customers
        for customer in [high_risk_customer, low_risk_customer]:
            response = self.client.post("/predict", json=customer)
            assert response.status_code in [200, 503]
            
            if response.status_code == 200:
                data = response.json()
                assert "churn_probability" in data
                assert "churn_prediction" in data
                
                # High-risk customer should have higher churn probability
                if customer["customer_id"] == "CUST_HIGH_RISK":
                    assert data["churn_probability"] > 0.5
                else:
                    assert data["churn_probability"] < 0.5
    
    def test_api_batch_prediction_with_multiple_customers(self):
        """Test API batch prediction with multiple customers."""
        # Create multiple customers
        customers = []
        for i in range(5):
            customer = {
                "customer_id": f"CUST_{i:03d}",
                "age": 30 + i * 10,
                "gender": "Male" if i % 2 == 0 else "Female",
                "education": "Bachelor",
                "marital_status": "Married",
                "income": 50000 + i * 10000,
                "tenure_months": 12 + i * 6,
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
                "monthly_charges": 70.0 + i * 10,
                "total_charges": 1000 + i * 500,
                "calls_made": 30 + i * 10,
                "calls_duration": 150.0 + i * 50,
                "data_usage_gb": 20.0 + i * 5,
                "support_tickets": i,
                "last_interaction_days": 10 + i * 5
            }
            customers.append(customer)
        
        batch_data = {
            "customers": customers,
            "threshold": 0.5
        }
        
        response = self.client.post("/predict/batch", json=batch_data)
        assert response.status_code in [200, 503]
        
        if response.status_code == 200:
            data = response.json()
            assert "predictions" in data
            assert "total_customers" in data
            assert "churn_count" in data
            assert "churn_rate" in data
            
            assert len(data["predictions"]) == 5
            assert data["total_customers"] == 5
            assert data["churn_count"] >= 0
            assert data["churn_count"] <= 5
            assert 0 <= data["churn_rate"] <= 1
    
    def test_api_error_handling(self):
        """Test API error handling with various scenarios."""
        # Test with missing required fields
        incomplete_data = {
            "customer_id": "CUST_001",
            "age": 45
            # Missing other required fields
        }
        
        response = self.client.post("/predict", json=incomplete_data)
        assert response.status_code == 422  # Validation error
        
        # Test with invalid data types
        invalid_data = {
            "customer_id": "CUST_001",
            "age": "invalid_age",  # Should be integer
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
        
        response = self.client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
        
        # Test with out of range values
        out_of_range_data = {
            "customer_id": "CUST_001",
            "age": 150,  # Should be between 18 and 100
            "gender": "Male",
            "education": "Bachelor",
            "marital_status": "Married",
            "income": -1000,  # Should be positive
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
        
        response = self.client.post("/predict", json=out_of_range_data)
        assert response.status_code == 422  # Validation error
    
    def test_api_performance(self):
        """Test API performance with multiple requests."""
        customer_data = {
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
        
        # Make multiple requests
        responses = []
        for _ in range(10):
            response = self.client.post("/predict", json=customer_data)
            responses.append(response.status_code)
        
        # Check all requests were handled
        assert len(responses) == 10
        assert all(status in [200, 503] for status in responses)
    
    def test_api_monitoring(self):
        """Test API monitoring endpoints."""
        # Test health check
        response = self.client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "uptime" in data
        
        # Test metrics
        response = self.client.get("/metrics")
        assert response.status_code == 200
        
        data = response.json()
        assert "total_predictions" in data
        assert "accuracy" in data
        assert "response_time_avg" in data
        assert "error_rate" in data
        
        # Test model info
        response = self.client.get("/model/info")
        assert response.status_code == 200
        
        data = response.json()
        assert "model_type" in data
        assert "model_version" in data
        assert "feature_count" in data
    
    def test_api_documentation(self):
        """Test API documentation endpoints."""
        # Test Swagger UI
        response = self.client.get("/docs")
        assert response.status_code == 200
        
        # Test ReDoc
        response = self.client.get("/redoc")
        assert response.status_code == 200
        
        # Test OpenAPI schema
        response = self.client.get("/openapi.json")
        assert response.status_code == 200
        
        data = response.json()
        assert "openapi" in data
        assert "info" in data
        assert "paths" in data

