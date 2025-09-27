# API Documentation

This document provides comprehensive documentation for the Customer Churn Prediction API.

## Table of Contents

- [Overview](#overview)
- [Authentication](#authentication)
- [Endpoints](#endpoints)
- [Request/Response Examples](#requestresponse-examples)
- [Error Handling](#error-handling)
- [Rate Limiting](#rate-limiting)
- [Monitoring](#monitoring)

## Overview

The Customer Churn Prediction API provides machine learning-based predictions for customer churn using a RESTful interface. The API is built with FastAPI and provides automatic documentation, validation, and type checking.

### Base URL

- **Development**: `http://localhost:8000`
- **Production**: `https://your-domain.com`

### API Version

Current version: `v1.0.0`

## Authentication

Currently, the API does not require authentication for basic usage. For production deployments, consider implementing:

- API Key authentication
- JWT tokens
- OAuth 2.0
- Basic authentication

## Endpoints

### Health Check

#### GET /health

Check the health status of the API and model.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "1.0.0",
  "model_loaded_at": "2024-01-15T09:00:00Z",
  "uptime": "2024-01-15T10:30:00Z"
}
```

### Model Information

#### GET /model/info

Get information about the loaded model.

**Response:**
```json
{
  "model_type": "XGBClassifier",
  "model_version": "1.0.0",
  "model_loaded_at": "2024-01-15T09:00:00Z",
  "feature_count": 25,
  "feature_names": ["age", "income", "tenure_months", ...]
}
```

### Predictions

#### POST /predict

Make a single customer churn prediction.

**Request Body:**
```json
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
```

**Response:**
```json
{
  "customer_id": "CUST_001",
  "churn_probability": 0.75,
  "churn_prediction": true,
  "confidence": 0.75,
  "model_version": "1.0.0",
  "prediction_timestamp": "2024-01-15T10:30:00Z"
}
```

#### POST /predict/batch

Make multiple customer churn predictions.

**Request Body:**
```json
{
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
```

**Response:**
```json
{
  "predictions": [
    {
      "customer_id": "CUST_001",
      "churn_probability": 0.75,
      "churn_prediction": true,
      "confidence": 0.75,
      "model_version": "1.0.0",
      "prediction_timestamp": "2024-01-15T10:30:00Z"
    }
  ],
  "total_customers": 1,
  "churn_count": 1,
  "churn_rate": 1.0
}
```

### Model Management

#### POST /model/reload

Reload the model (admin only).

**Response:**
```json
{
  "message": "Model reload initiated"
}
```

### Metrics

#### GET /metrics

Get model performance metrics.

**Response:**
```json
{
  "total_predictions": 1000,
  "accuracy": 0.85,
  "response_time_avg": 0.05,
  "error_rate": 0.02
}
```

## Request/Response Examples

### cURL Examples

#### Single Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

#### Batch Prediction

```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

#### Health Check

```bash
curl -X GET "http://localhost:8000/health"
```

### Python Examples

#### Using requests library

```python
import requests
import json

# Single prediction
url = "http://localhost:8000/predict"
data = {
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

response = requests.post(url, json=data)
result = response.json()
print(f"Prediction: {result['churn_prediction']}")
print(f"Probability: {result['churn_probability']}")
```

#### Using httpx library

```python
import httpx

async def predict_churn(customer_data):
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/predict",
            json=customer_data
        )
        return response.json()

# Usage
customer_data = {
    "customer_id": "CUST_001",
    "age": 45,
    "gender": "Male",
    # ... other fields
}

result = await predict_churn(customer_data)
```

### JavaScript Examples

#### Using fetch API

```javascript
async function predictChurn(customerData) {
    const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(customerData)
    });
    
    return await response.json();
}

// Usage
const customerData = {
    customer_id: "CUST_001",
    age: 45,
    gender: "Male",
    education: "Bachelor",
    // ... other fields
};

predictChurn(customerData)
    .then(result => {
        console.log('Prediction:', result.churn_prediction);
        console.log('Probability:', result.churn_probability);
    })
    .catch(error => console.error('Error:', error));
```

## Error Handling

### HTTP Status Codes

- `200 OK`: Successful request
- `400 Bad Request`: Invalid request data
- `422 Unprocessable Entity`: Validation error
- `500 Internal Server Error`: Server error
- `503 Service Unavailable`: Model not loaded

### Error Response Format

```json
{
  "error": "Validation Error",
  "detail": "Field 'age' is required",
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Common Errors

#### Validation Errors

```json
{
  "error": "Validation Error",
  "detail": [
    {
      "loc": ["body", "age"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

#### Model Not Loaded

```json
{
  "error": "Model not loaded",
  "detail": "The model could not be loaded from the specified path"
}
```

#### Prediction Failed

```json
{
  "error": "Prediction failed",
  "detail": "An error occurred while making the prediction"
}
```

## Rate Limiting

The API implements rate limiting to prevent abuse:

- **Default**: 10 requests per second per IP
- **Burst**: 20 requests per second per IP
- **MLflow endpoints**: 5 requests per second per IP

### Rate Limit Headers

```
X-RateLimit-Limit: 10
X-RateLimit-Remaining: 9
X-RateLimit-Reset: 1642248000
```

### Rate Limit Exceeded Response

```json
{
  "error": "Rate limit exceeded",
  "detail": "Too many requests. Please try again later."
}
```

## Monitoring

### Health Checks

The API provides several health check endpoints:

- `/health`: Basic health status
- `/metrics`: Performance metrics
- `/model/info`: Model information

### Metrics Endpoints

- `/metrics`: Prometheus-compatible metrics
- `/health`: Health status
- `/model/info`: Model details

### Logging

The API logs all requests and responses:

```json
{
  "timestamp": "2024-01-15T10:30:00Z",
  "level": "INFO",
  "message": "API request",
  "method": "POST",
  "path": "/predict",
  "status_code": 200,
  "response_time": 0.05
}
```

### Performance Monitoring

Key metrics tracked:

- Request count and duration
- Model prediction accuracy
- Error rates
- System resource usage
- Database performance

## Interactive Documentation

The API provides interactive documentation:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

These interfaces allow you to:

- Test API endpoints directly
- View request/response schemas
- Download OpenAPI specification
- Explore available endpoints

## SDKs and Client Libraries

### Python SDK

```python
from churn_prediction_sdk import ChurnPredictionClient

client = ChurnPredictionClient(base_url="http://localhost:8000")

# Single prediction
result = client.predict(customer_data)

# Batch prediction
results = client.predict_batch(customers_data)
```

### JavaScript SDK

```javascript
import { ChurnPredictionClient } from 'churn-prediction-sdk';

const client = new ChurnPredictionClient('http://localhost:8000');

// Single prediction
const result = await client.predict(customerData);

// Batch prediction
const results = await client.predictBatch(customersData);
```

## Testing

### Unit Tests

```bash
pytest tests/unit/
```

### Integration Tests

```bash
pytest tests/integration/
```

### Load Tests

```bash
python scripts/load_test.py
```

### API Testing

```bash
# Test health endpoint
curl http://localhost:8000/health

# Test prediction endpoint
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @test_data.json
```

## Security

### HTTPS

Always use HTTPS in production:

```bash
# Generate SSL certificate
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes

# Start with HTTPS
uvicorn src.api.main:app --ssl-keyfile=key.pem --ssl-certfile=cert.pem
```

### CORS

Configure CORS for cross-origin requests:

```python
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://yourdomain.com"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
```

### Input Validation

All inputs are validated using Pydantic models:

- Type checking
- Range validation
- Required field validation
- Custom validation rules

## Support

For API support:

1. Check the [Deployment Guide](DEPLOYMENT.md) for setup issues
2. Review the [Troubleshooting Guide](TROUBLESHOOTING.md) for common problems
3. Create an issue in the repository for bugs or feature requests
4. Check the interactive documentation at `/docs` endpoint
