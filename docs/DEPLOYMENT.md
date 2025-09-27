# Deployment Guide

This guide provides step-by-step instructions for deploying the Customer Churn Prediction system to various cloud platforms.

## Table of Contents

- [Prerequisites](#prerequisites)
- [Local Development](#local-development)
- [Docker Deployment](#docker-deployment)
- [AWS Deployment](#aws-deployment)
- [Azure Deployment](#azure-deployment)
- [Google Cloud Deployment](#google-cloud-deployment)
- [Monitoring Setup](#monitoring-setup)
- [Troubleshooting](#troubleshooting)

## Prerequisites

### System Requirements

- Python 3.9+
- Docker 20.10+
- Docker Compose 2.0+
- Git

### Cloud Platform Requirements

#### AWS
- AWS CLI 2.0+
- AWS Account with appropriate permissions
- Docker installed

#### Azure
- Azure CLI 2.0+
- Azure Account with appropriate permissions
- Docker installed

#### Google Cloud
- gcloud CLI 400.0+
- Google Cloud Account with appropriate permissions
- Docker installed

## Local Development

### 1. Clone Repository

```bash
git clone <repository-url>
cd customer-churn-mlops
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Set Up Environment Variables

```bash
cp config/environment.example .env
# Edit .env with your configuration
```

### 5. Start Services

```bash
# Start MLflow server
./scripts/start_mlflow.sh

# Start the API
uvicorn src.api.main:app --reload
```

## Docker Deployment

### 1. Build Docker Image

```bash
docker build -t churn-prediction-api .
```

### 2. Run with Docker Compose

```bash
docker-compose up -d
```

### 3. Access Services

- API: http://localhost:8000
- MLflow UI: http://localhost:5000
- Grafana: http://localhost:3000
- Prometheus: http://localhost:9090

## AWS Deployment

### 1. Prerequisites

```bash
# Install AWS CLI
pip install awscli

# Configure AWS credentials
aws configure
```

### 2. Deploy to AWS

```bash
# Make script executable
chmod +x scripts/deploy_aws.sh

# Deploy application
./scripts/deploy_aws.sh deploy
```

### 3. Verify Deployment

```bash
# Check ECS service status
aws ecs describe-services --cluster churn-prediction-cluster --services churn-prediction-service

# Get service URL
aws elbv2 describe-load-balancers --names churn-prediction-lb
```

### 4. Cleanup

```bash
./scripts/deploy_aws.sh cleanup
```

## Azure Deployment

### 1. Prerequisites

```bash
# Install Azure CLI
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash

# Login to Azure
az login
```

### 2. Deploy to Azure

```bash
# Make script executable
chmod +x scripts/deploy_azure.sh

# Deploy application
./scripts/deploy_azure.sh deploy
```

### 3. Verify Deployment

```bash
# Check container group status
az container show --name churn-prediction-cg --resource-group churn-prediction-rg

# Get service URL
az container show --name churn-prediction-cg --resource-group churn-prediction-rg --query ipAddress.fqdn
```

### 4. Cleanup

```bash
./scripts/deploy_azure.sh cleanup
```

## Google Cloud Deployment

### 1. Prerequisites

```bash
# Install gcloud CLI
curl https://sdk.cloud.google.com | bash

# Login to Google Cloud
gcloud auth login
```

### 2. Deploy to Google Cloud

```bash
# Make script executable
chmod +x scripts/deploy_gcp.sh

# Deploy application
./scripts/deploy_gcp.sh deploy
```

### 3. Verify Deployment

```bash
# Check Cloud Run service
gcloud run services describe churn-prediction-api --region=us-central1

# Get service URL
gcloud run services describe churn-prediction-api --region=us-central1 --format="value(status.url)"
```

### 4. Cleanup

```bash
./scripts/deploy_gcp.sh cleanup
```

## Monitoring Setup

### 1. Prometheus Configuration

```yaml
# config/prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'churn-prediction-api'
    static_configs:
      - targets: ['api:8000']
    metrics_path: '/metrics'
    scrape_interval: 5s
```

### 2. Grafana Dashboard

1. Access Grafana at http://localhost:3000
2. Login with admin/admin
3. Add Prometheus as data source
4. Import dashboard from `config/grafana/dashboard.json`

### 3. Application Metrics

The application exposes metrics at `/metrics` endpoint:

- `api_requests_total`: Total API requests
- `api_request_duration_seconds`: Request duration
- `model_predictions_total`: Total model predictions
- `model_accuracy`: Model accuracy
- `system_cpu_usage_percent`: CPU usage
- `system_memory_usage_percent`: Memory usage

## Troubleshooting

### Common Issues

#### 1. Docker Build Fails

```bash
# Check Docker daemon
docker info

# Clean Docker cache
docker system prune -a
```

#### 2. Database Connection Issues

```bash
# Check database status
docker-compose ps postgres

# View database logs
docker-compose logs postgres
```

#### 3. Model Loading Issues

```bash
# Check model file exists
ls -la models/

# Verify model file
python -c "import joblib; print(joblib.load('models/best_model.pkl'))"
```

#### 4. API Not Responding

```bash
# Check API logs
docker-compose logs api

# Test API health
curl http://localhost:8000/health
```

### Logs and Debugging

#### View Application Logs

```bash
# Docker Compose
docker-compose logs -f api

# Kubernetes
kubectl logs -f deployment/churn-prediction-api
```

#### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
export DEBUG=true

# Start API in debug mode
uvicorn src.api.main:app --reload --log-level debug
```

### Performance Optimization

#### 1. Database Optimization

```sql
-- Create indexes for better performance
CREATE INDEX idx_customer_id ON customers(customer_id);
CREATE INDEX idx_created_at ON customers(created_at);
```

#### 2. Caching

```bash
# Enable Redis caching
export REDIS_URL=redis://localhost:6379
```

#### 3. Load Balancing

```yaml
# docker-compose.yml
services:
  api:
    deploy:
      replicas: 3
```

### Security Considerations

#### 1. Environment Variables

- Never commit `.env` files
- Use secret management services
- Rotate credentials regularly

#### 2. Network Security

- Use HTTPS in production
- Configure firewall rules
- Enable VPC for cloud deployments

#### 3. Data Protection

- Encrypt data at rest
- Use secure connections
- Implement access controls

### Backup and Recovery

#### 1. Database Backup

```bash
# PostgreSQL backup
pg_dump -h localhost -U churn_user churn_db > backup.sql

# Restore from backup
psql -h localhost -U churn_user churn_db < backup.sql
```

#### 2. Model Backup

```bash
# Backup model files
tar -czf models_backup.tar.gz models/

# Restore models
tar -xzf models_backup.tar.gz
```

#### 3. Configuration Backup

```bash
# Backup configuration
tar -czf config_backup.tar.gz config/

# Restore configuration
tar -xzf config_backup.tar.gz
```

## Support

For additional support:

1. Check the [README.md](../README.md) for general information
2. Review the [API Documentation](../docs/API.md) for API details
3. Check the [Troubleshooting Guide](../docs/TROUBLESHOOTING.md) for common issues
4. Create an issue in the repository for bugs or feature requests

