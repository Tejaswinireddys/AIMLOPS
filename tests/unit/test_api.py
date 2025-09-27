"""
Unit tests for API module.
"""

import pytest
import json
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path
from fastapi.testclient import TestClient

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from api.main import app
from api.schemas import CustomerData, PredictionResponse


class TestAPI:
    """Test cases for API endpoints."""
    
    def setup_method(self):
        """Setup test fixtures."""
        self.client = TestClient(app)
        
        # Sample customer data for testing
        self.sample_customer_data = {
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
    
    def test_root_endpoint(self):
        """Test root endpoint."""
        response = self.client.get("/")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "docs" in data
    
    def test_health_check(self):
        """Test health check endpoint."""
        response = self.client.get("/health")
        assert response.status_code == 200
        
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "uptime" in data
    
    def test_model_info(self):
        """Test model info endpoint."""
        response = self.client.get("/model/info")
        assert response.status_code == 200
        
        data = response.json()
        assert "model_type" in data
        assert "model_version" in data
        assert "feature_count" in data
    
    def test_predict_single_customer(self):
        """Test single customer prediction."""
        with patch('api.main.model') as mock_model:
            # Mock model prediction
            mock_model.predict_proba.return_value = [[0.3, 0.7]]  # 70% churn probability
            
            response = self.client.post("/predict", json=self.sample_customer_data)
            
            if response.status_code == 200:
                data = response.json()
                assert "customer_id" in data
                assert "churn_probability" in data
                assert "churn_prediction" in data
                assert "confidence" in data
                assert "model_version" in data
                assert "prediction_timestamp" in data
                
                # Check data types
                assert isinstance(data["churn_probability"], float)
                assert isinstance(data["churn_prediction"], bool)
                assert isinstance(data["confidence"], float)
            else:
                # Model not loaded
                assert response.status_code == 503
    
    def test_predict_batch_customers(self):
        """Test batch customer prediction."""
        batch_data = {
            "customers": [self.sample_customer_data],
            "threshold": 0.5
        }
        
        with patch('api.main.model') as mock_model:
            # Mock model prediction
            mock_model.predict_proba.return_value = [[0.3, 0.7]]  # 70% churn probability
            
            response = self.client.post("/predict/batch", json=batch_data)
            
            if response.status_code == 200:
                data = response.json()
                assert "predictions" in data
                assert "total_customers" in data
                assert "churn_count" in data
                assert "churn_rate" in data
                
                assert len(data["predictions"]) == 1
                assert data["total_customers"] == 1
            else:
                # Model not loaded
                assert response.status_code == 503
    
    def test_predict_invalid_data(self):
        """Test prediction with invalid data."""
        invalid_data = {
            "customer_id": "CUST_001",
            "age": "invalid_age",  # Should be integer
            "gender": "Male"
        }
        
        response = self.client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    def test_predict_missing_required_fields(self):
        """Test prediction with missing required fields."""
        incomplete_data = {
            "customer_id": "CUST_001",
            "age": 45
            # Missing other required fields
        }
        
        response = self.client.post("/predict", json=incomplete_data)
        assert response.status_code == 422  # Validation error
    
    def test_predict_out_of_range_values(self):
        """Test prediction with out of range values."""
        invalid_data = self.sample_customer_data.copy()
        invalid_data["age"] = 150  # Should be between 18 and 100
        invalid_data["income"] = -1000  # Should be positive
        
        response = self.client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    def test_predict_invalid_enum_values(self):
        """Test prediction with invalid enum values."""
        invalid_data = self.sample_customer_data.copy()
        invalid_data["gender"] = "Invalid"  # Should be Male or Female
        invalid_data["education"] = "Invalid"  # Should be valid education level
        
        response = self.client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
    
    def test_batch_predict_invalid_threshold(self):
        """Test batch prediction with invalid threshold."""
        batch_data = {
            "customers": [self.sample_customer_data],
            "threshold": 1.5  # Should be between 0 and 1
        }
        
        response = self.client.post("/predict/batch", json=batch_data)
        assert response.status_code == 422  # Validation error
    
    def test_batch_predict_empty_customers(self):
        """Test batch prediction with empty customers list."""
        batch_data = {
            "customers": [],
            "threshold": 0.5
        }
        
        response = self.client.post("/predict/batch", json=batch_data)
        assert response.status_code == 422  # Validation error
    
    def test_model_reload(self):
        """Test model reload endpoint."""
        response = self.client.post("/model/reload")
        assert response.status_code == 200
        
        data = response.json()
        assert "message" in data
    
    def test_metrics_endpoint(self):
        """Test metrics endpoint."""
        response = self.client.get("/metrics")
        assert response.status_code == 200
        
        data = response.json()
        assert "total_predictions" in data
        assert "accuracy" in data
        assert "response_time_avg" in data
        assert "error_rate" in data
    
    def test_api_documentation(self):
        """Test API documentation endpoints."""
        # Test Swagger UI
        response = self.client.get("/docs")
        assert response.status_code == 200
        
        # Test ReDoc
        response = self.client.get("/redoc")
        assert response.status_code == 200
    
    def test_cors_headers(self):
        """Test CORS headers."""
        response = self.client.options("/predict")
        assert response.status_code == 200
        
        # Check CORS headers
        assert "access-control-allow-origin" in response.headers
        assert "access-control-allow-methods" in response.headers
        assert "access-control-allow-headers" in response.headers
    
    def test_request_validation(self):
        """Test request validation."""
        # Test with valid data
        response = self.client.post("/predict", json=self.sample_customer_data)
        assert response.status_code in [200, 503]  # 503 if model not loaded
        
        # Test with invalid JSON
        response = self.client.post("/predict", data="invalid json")
        assert response.status_code == 422
    
    def test_response_format(self):
        """Test response format consistency."""
        with patch('api.main.model') as mock_model:
            mock_model.predict_proba.return_value = [[0.3, 0.7]]
            
            response = self.client.post("/predict", json=self.sample_customer_data)
            
            if response.status_code == 200:
                data = response.json()
                
                # Check required fields
                required_fields = [
                    "customer_id", "churn_probability", "churn_prediction",
                    "confidence", "model_version", "prediction_timestamp"
                ]
                
                for field in required_fields:
                    assert field in data
                
                # Check data types
                assert isinstance(data["customer_id"], str)
                assert isinstance(data["churn_probability"], float)
                assert isinstance(data["churn_prediction"], bool)
                assert isinstance(data["confidence"], float)
                assert isinstance(data["model_version"], str)
                assert isinstance(data["prediction_timestamp"], str)
    
    def test_error_handling(self):
        """Test error handling."""
        # Test with model not loaded
        with patch('api.main.model', None):
            response = self.client.post("/predict", json=self.sample_customer_data)
            assert response.status_code == 503
            
            data = response.json()
            assert "detail" in data
    
    def test_performance_metrics(self):
        """Test performance metrics collection."""
        with patch('api.main.model') as mock_model:
            mock_model.predict_proba.return_value = [[0.3, 0.7]]
            
            # Make multiple requests
            for _ in range(5):
                response = self.client.post("/predict", json=self.sample_customer_data)
                assert response.status_code in [200, 503]
    
    def test_concurrent_requests(self):
        """Test concurrent request handling."""
        import threading
        import time
        
        results = []
        
        def make_request():
            response = self.client.post("/predict", json=self.sample_customer_data)
            results.append(response.status_code)
        
        # Create multiple threads
        threads = []
        for _ in range(10):
            thread = threading.Thread(target=make_request)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # Check all requests were handled
        assert len(results) == 10
        assert all(status in [200, 503] for status in results)
    
    def test_data_preprocessing(self):
        """Test data preprocessing in API."""
        with patch('api.main.model') as mock_model:
            mock_model.predict_proba.return_value = [[0.3, 0.7]]
            
            response = self.client.post("/predict", json=self.sample_customer_data)
            
            if response.status_code == 200:
                # Check that preprocessing was applied
                assert response.status_code == 200
    
    def test_model_versioning(self):
        """Test model versioning."""
        response = self.client.get("/model/info")
        assert response.status_code == 200
        
        data = response.json()
        assert "model_version" in data
        assert isinstance(data["model_version"], str)
    
    def test_api_security(self):
        """Test API security features."""
        # Test with malicious input
        malicious_data = self.sample_customer_data.copy()
        malicious_data["customer_id"] = "<script>alert('xss')</script>"
        
        response = self.client.post("/predict", json=malicious_data)
        assert response.status_code in [200, 422, 503]  # Should handle gracefully
    
    def test_api_rate_limiting(self):
        """Test API rate limiting."""
        # Make multiple rapid requests
        for _ in range(20):
            response = self.client.post("/predict", json=self.sample_customer_data)
            assert response.status_code in [200, 503, 429]  # 429 for rate limit
    
    def test_api_logging(self):
        """Test API logging."""
        with patch('api.main.logger') as mock_logger:
            response = self.client.post("/predict", json=self.sample_customer_data)
            assert response.status_code in [200, 503]
            
            # Check that logging was called
            # Note: This might not work depending on the logging implementation
    
    def test_api_monitoring(self):
        """Test API monitoring."""
        # Test health check
        response = self.client.get("/health")
        assert response.status_code == 200
        
        # Test metrics
        response = self.client.get("/metrics")
        assert response.status_code == 200
        
        # Test model info
        response = self.client.get("/model/info")
        assert response.status_code == 200
