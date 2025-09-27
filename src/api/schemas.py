"""
Pydantic schemas for API request/response models.

This module defines the data models used for API requests and responses.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class Gender(str, Enum):
    """Gender enumeration."""
    MALE = "Male"
    FEMALE = "Female"


class Education(str, Enum):
    """Education level enumeration."""
    HIGH_SCHOOL = "High School"
    BACHELOR = "Bachelor"
    MASTER = "Master"
    PHD = "PhD"


class MaritalStatus(str, Enum):
    """Marital status enumeration."""
    SINGLE = "Single"
    MARRIED = "Married"
    DIVORCED = "Divorced"


class ContractType(str, Enum):
    """Contract type enumeration."""
    MONTH_TO_MONTH = "Month-to-month"
    ONE_YEAR = "One year"
    TWO_YEAR = "Two year"


class InternetService(str, Enum):
    """Internet service enumeration."""
    DSL = "DSL"
    FIBER_OPTIC = "Fiber optic"
    NO = "No"


class ServiceStatus(str, Enum):
    """Service status enumeration."""
    YES = "Yes"
    NO = "No"
    NO_PHONE_SERVICE = "No phone service"
    NO_INTERNET_SERVICE = "No internet service"


class PaymentMethod(str, Enum):
    """Payment method enumeration."""
    ELECTRONIC_CHECK = "Electronic check"
    MAILED_CHECK = "Mailed check"
    BANK_TRANSFER = "Bank transfer"
    CREDIT_CARD = "Credit card"


class BillingStatus(str, Enum):
    """Billing status enumeration."""
    YES = "Yes"
    NO = "No"


class CustomerData(BaseModel):
    """Customer data input schema."""
    customer_id: str = Field(..., description="Unique customer identifier")
    age: int = Field(..., ge=18, le=100, description="Customer age")
    gender: Gender = Field(..., description="Customer gender")
    education: Education = Field(..., description="Education level")
    marital_status: MaritalStatus = Field(..., description="Marital status")
    income: float = Field(..., ge=0, description="Annual income")
    tenure_months: int = Field(..., ge=0, description="Tenure in months")
    contract_type: ContractType = Field(..., description="Contract type")
    internet_service: InternetService = Field(..., description="Internet service type")
    phone_service: ServiceStatus = Field(..., description="Phone service status")
    multiple_lines: ServiceStatus = Field(..., description="Multiple lines status")
    online_security: ServiceStatus = Field(..., description="Online security status")
    online_backup: ServiceStatus = Field(..., description="Online backup status")
    device_protection: ServiceStatus = Field(..., description="Device protection status")
    tech_support: ServiceStatus = Field(..., description="Tech support status")
    streaming_tv: ServiceStatus = Field(..., description="Streaming TV status")
    streaming_movies: ServiceStatus = Field(..., description="Streaming movies status")
    payment_method: PaymentMethod = Field(..., description="Payment method")
    paperless_billing: BillingStatus = Field(..., description="Paperless billing status")
    monthly_charges: float = Field(..., ge=0, description="Monthly charges")
    total_charges: float = Field(..., ge=0, description="Total charges")
    calls_made: int = Field(..., ge=0, description="Number of calls made")
    calls_duration: float = Field(..., ge=0, description="Total call duration")
    data_usage_gb: float = Field(..., ge=0, description="Data usage in GB")
    support_tickets: int = Field(..., ge=0, description="Number of support tickets")
    last_interaction_days: int = Field(..., ge=0, description="Days since last interaction")

    class Config:
        schema_extra = {
            "example": {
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
        }


class PredictionResponse(BaseModel):
    """Prediction response schema."""
    customer_id: str = Field(..., description="Customer identifier")
    churn_probability: float = Field(..., ge=0, le=1, description="Probability of churn")
    churn_prediction: bool = Field(..., description="Binary churn prediction")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    model_version: str = Field(..., description="Model version used")
    prediction_timestamp: str = Field(..., description="Timestamp of prediction")

    class Config:
        schema_extra = {
            "example": {
                "customer_id": "CUST_001",
                "churn_probability": 0.75,
                "churn_prediction": True,
                "confidence": 0.75,
                "model_version": "1.0.0",
                "prediction_timestamp": "2024-01-15T10:30:00Z"
            }
        }


class BatchPredictionRequest(BaseModel):
    """Batch prediction request schema."""
    customers: List[CustomerData] = Field(..., description="List of customer data")
    threshold: float = Field(0.5, ge=0, le=1, description="Churn prediction threshold")

    class Config:
        schema_extra = {
            "example": {
                "customers": [
                    {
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
                ],
                "threshold": 0.5
            }
        }


class BatchPredictionResponse(BaseModel):
    """Batch prediction response schema."""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_customers: int = Field(..., description="Total number of customers")
    churn_count: int = Field(..., description="Number of customers predicted to churn")
    churn_rate: float = Field(..., description="Overall churn rate")

    class Config:
        schema_extra = {
            "example": {
                "predictions": [
                    {
                        "customer_id": "CUST_001",
                        "churn_probability": 0.75,
                        "churn_prediction": True,
                        "confidence": 0.75,
                        "model_version": "1.0.0",
                        "prediction_timestamp": "2024-01-15T10:30:00Z"
                    }
                ],
                "total_customers": 1,
                "churn_count": 1,
                "churn_rate": 1.0
            }
        }


class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_version: Optional[str] = Field(None, description="Model version")
    model_loaded_at: Optional[str] = Field(None, description="When model was loaded")
    uptime: str = Field(..., description="Service uptime")

    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "model_version": "1.0.0",
                "model_loaded_at": "2024-01-15T09:00:00Z",
                "uptime": "2024-01-15T10:30:00Z"
            }
        }


class ModelInfo(BaseModel):
    """Model information schema."""
    model_type: str = Field(..., description="Type of model")
    model_version: str = Field(..., description="Model version")
    model_loaded_at: str = Field(..., description="When model was loaded")
    feature_count: int = Field(..., description="Number of features")
    feature_names: List[str] = Field(..., description="List of feature names")

    class Config:
        schema_extra = {
            "example": {
                "model_type": "XGBClassifier",
                "model_version": "1.0.0",
                "model_loaded_at": "2024-01-15T09:00:00Z",
                "feature_count": 25,
                "feature_names": ["age", "income", "tenure_months", ...]
            }
        }


class MetricsResponse(BaseModel):
    """Metrics response schema."""
    total_predictions: int = Field(..., description="Total number of predictions made")
    accuracy: float = Field(..., description="Model accuracy")
    response_time_avg: float = Field(..., description="Average response time in seconds")
    error_rate: float = Field(..., description="Error rate")

    class Config:
        schema_extra = {
            "example": {
                "total_predictions": 1000,
                "accuracy": 0.85,
                "response_time_avg": 0.05,
                "error_rate": 0.02
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Error details")
    timestamp: str = Field(..., description="Error timestamp")

    class Config:
        schema_extra = {
            "example": {
                "error": "Model not loaded",
                "detail": "The model could not be loaded from the specified path",
                "timestamp": "2024-01-15T10:30:00Z"
            }
        }

