"""
FastAPI application for customer churn prediction model serving.

This module provides REST API endpoints for model inference,
health checks, and model management.
"""

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any
import logging
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import os
from datetime import datetime
import uvicorn

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn using machine learning models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and metadata
model = None
model_metadata = None
feature_names = None
model_version = None
model_loaded_at = None


class CustomerData(BaseModel):
    """Pydantic model for customer data input."""
    customer_id: str = Field(..., description="Unique customer identifier")
    age: int = Field(..., ge=18, le=100, description="Customer age")
    gender: str = Field(..., description="Customer gender")
    education: str = Field(..., description="Education level")
    marital_status: str = Field(..., description="Marital status")
    income: float = Field(..., ge=0, description="Annual income")
    tenure_months: int = Field(..., ge=0, description="Tenure in months")
    contract_type: str = Field(..., description="Contract type")
    internet_service: str = Field(..., description="Internet service type")
    phone_service: str = Field(..., description="Phone service status")
    multiple_lines: str = Field(..., description="Multiple lines status")
    online_security: str = Field(..., description="Online security status")
    online_backup: str = Field(..., description="Online backup status")
    device_protection: str = Field(..., description="Device protection status")
    tech_support: str = Field(..., description="Tech support status")
    streaming_tv: str = Field(..., description="Streaming TV status")
    streaming_movies: str = Field(..., description="Streaming movies status")
    payment_method: str = Field(..., description="Payment method")
    paperless_billing: str = Field(..., description="Paperless billing status")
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
    """Pydantic model for prediction response."""
    customer_id: str
    churn_probability: float = Field(..., ge=0, le=1, description="Probability of churn")
    churn_prediction: bool = Field(..., description="Binary churn prediction")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    model_version: str
    prediction_timestamp: str


class BatchPredictionRequest(BaseModel):
    """Pydantic model for batch prediction request."""
    customers: List[CustomerData] = Field(..., description="List of customer data")
    threshold: float = Field(0.5, ge=0, le=1, description="Churn prediction threshold")


class BatchPredictionResponse(BaseModel):
    """Pydantic model for batch prediction response."""
    predictions: List[PredictionResponse]
    total_customers: int
    churn_count: int
    churn_rate: float


class HealthResponse(BaseModel):
    """Pydantic model for health check response."""
    status: str
    model_loaded: bool
    model_version: Optional[str]
    model_loaded_at: Optional[str]
    uptime: str


def load_model():
    """Load the trained model and metadata."""
    global model, model_metadata, feature_names, model_version, model_loaded_at
    
    try:
        # Load model
        model_path = Path("models/best_model.pkl")
        if not model_path.exists():
            raise FileNotFoundError("Model file not found")
        
        model = joblib.load(model_path)
        logger.info("Model loaded successfully")
        
        # Load metadata
        metadata_path = Path("data/processed/feature_metadata.pkl")
        if metadata_path.exists():
            import pickle
            with open(metadata_path, 'rb') as f:
                model_metadata = pickle.load(f)
                feature_names = model_metadata.get('feature_names', [])
        
        model_version = "1.0.0"  # You can load this from metadata
        model_loaded_at = datetime.now().isoformat()
        
        logger.info(f"Model loaded at {model_loaded_at}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


def preprocess_customer_data(customer_data: CustomerData) -> pd.DataFrame:
    """Preprocess customer data for model prediction."""
    # Convert to dictionary
    data_dict = customer_data.dict()
    
    # Create DataFrame
    df = pd.DataFrame([data_dict])
    
    # Apply feature engineering (simplified version)
    # In production, you would use the same preprocessing pipeline
    df = create_interaction_features(df)
    df = create_aggregation_features(df)
    df = create_temporal_features(df)
    df = create_statistical_features(df)
    
    # Encode categorical features (simplified)
    categorical_columns = [
        'gender', 'education', 'marital_status', 'contract_type',
        'internet_service', 'phone_service', 'multiple_lines',
        'online_security', 'online_backup', 'device_protection',
        'tech_support', 'streaming_tv', 'streaming_movies',
        'payment_method', 'paperless_billing'
    ]
    
    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].astype('category').cat.codes
    
    # Select features that match training data
    if feature_names:
        available_features = [f for f in feature_names if f in df.columns]
        df = df[available_features]
    else:
        # Fallback to all numerical columns
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        df = df[numerical_cols]
    
    return df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features."""
    df_features = df.copy()
    
    if 'age' in df.columns and 'tenure_months' in df.columns:
        df_features['age_tenure_ratio'] = df['age'] / (df['tenure_months'] + 1)
    
    if 'monthly_charges' in df.columns and 'income' in df.columns:
        df_features['charges_income_ratio'] = df['monthly_charges'] / (df['income'] + 1)
    
    return df_features


def create_aggregation_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create aggregation features."""
    df_features = df.copy()
    
    if 'monthly_charges' in df.columns and 'tenure_months' in df.columns:
        df_features['customer_lifetime_value'] = df['monthly_charges'] * df['tenure_months']
    
    return df_features


def create_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal features."""
    df_features = df.copy()
    
    if 'tenure_months' in df.columns:
        df_features['tenure_category'] = pd.cut(
            df['tenure_months'],
            bins=[0, 12, 24, 36, float('inf')],
            labels=[0, 1, 2, 3]
        )
    
    return df_features


def create_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create statistical features."""
    df_features = df.copy()
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numerical_cols:
        if col != 'customer_id':
            mean_val = df[col].mean()
            std_val = df[col].std()
            if std_val > 0:
                df_features[f'{col}_zscore'] = (df[col] - mean_val) / std_val
    
    return df_features


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    try:
        load_model()
        logger.info("API startup completed successfully")
    except Exception as e:
        logger.error(f"API startup failed: {e}")


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "Customer Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    uptime = datetime.now().isoformat()
    
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_version=model_version,
        model_loaded_at=model_loaded_at,
        uptime=uptime
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(customer_data: CustomerData):
    """Predict customer churn for a single customer."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Preprocess customer data
        processed_data = preprocess_customer_data(customer_data)
        
        # Make prediction
        churn_probability = model.predict_proba(processed_data)[0][1]
        churn_prediction = churn_probability > 0.5
        confidence = max(churn_probability, 1 - churn_probability)
        
        return PredictionResponse(
            customer_id=customer_data.customer_id,
            churn_probability=float(churn_probability),
            churn_prediction=bool(churn_prediction),
            confidence=float(confidence),
            model_version=model_version or "unknown",
            prediction_timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_churn_batch(request: BatchPredictionRequest):
    """Predict customer churn for multiple customers."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        predictions = []
        churn_count = 0
        
        for customer_data in request.customers:
            # Preprocess customer data
            processed_data = preprocess_customer_data(customer_data)
            
            # Make prediction
            churn_probability = model.predict_proba(processed_data)[0][1]
            churn_prediction = churn_probability > request.threshold
            confidence = max(churn_probability, 1 - churn_probability)
            
            if churn_prediction:
                churn_count += 1
            
            predictions.append(PredictionResponse(
                customer_id=customer_data.customer_id,
                churn_probability=float(churn_probability),
                churn_prediction=bool(churn_prediction),
                confidence=float(confidence),
                model_version=model_version or "unknown",
                prediction_timestamp=datetime.now().isoformat()
            ))
        
        churn_rate = churn_count / len(predictions) if predictions else 0
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            churn_count=churn_count,
            churn_rate=churn_rate
        )
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.get("/model/info")
async def get_model_info():
    """Get model information."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "model_version": model_version,
        "model_loaded_at": model_loaded_at,
        "feature_count": len(feature_names) if feature_names else 0,
        "feature_names": feature_names[:10] if feature_names else []  # Show first 10 features
    }


@app.post("/model/reload")
async def reload_model(background_tasks: BackgroundTasks):
    """Reload the model."""
    def reload():
        try:
            load_model()
            logger.info("Model reloaded successfully")
        except Exception as e:
            logger.error(f"Model reload failed: {e}")
    
    background_tasks.add_task(reload)
    return {"message": "Model reload initiated"}


@app.get("/metrics")
async def get_metrics():
    """Get model performance metrics."""
    # This would typically connect to a metrics store
    return {
        "total_predictions": 0,  # Would be tracked in production
        "accuracy": 0.0,
        "response_time_avg": 0.0,
        "error_rate": 0.0
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
