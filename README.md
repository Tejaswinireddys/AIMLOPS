# Customer Churn Prediction - End-to-End MLOps Project

This project demonstrates a complete MLOps pipeline for predicting customer churn using machine learning. It includes data collection, preprocessing, model training, deployment, and monitoring with industry best practices.

## 🎯 Project Overview

**Goal**: Predict customer churn using machine learning with a complete MLOps pipeline
**Problem Type**: Binary Classification
**Business Impact**: Reduce customer churn by identifying at-risk customers early

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │───▶│  Data Pipeline  │───▶│  Model Training │
│   (CSV, APIs)   │    │  (Preprocessing) │    │  (MLflow + Optuna)│
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                                       │
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Monitoring    │◀───│   Model API     │◀───│  Model Registry │
│  (Evidently AI) │    │   (FastAPI)     │    │    (MLflow)     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 📁 Project Structure

```
├── data/                   # Data storage
│   ├── raw/              # Raw data files
│   ├── processed/        # Processed data
│   └── external/         # External data sources
├── src/                   # Source code
│   ├── data/             # Data processing modules
│   ├── features/         # Feature engineering
│   ├── models/           # Model training and evaluation
│   ├── api/              # FastAPI application
│   └── monitoring/       # Monitoring and logging
├── notebooks/            # Jupyter notebooks for EDA
├── tests/                # Unit and integration tests
├── docker/               # Docker configurations
├── .github/              # GitHub Actions CI/CD
├── config/               # Configuration files
├── scripts/              # Utility scripts
└── docs/                 # Documentation
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- Docker and Docker Compose
- Git
- Cloud account (AWS/Azure/GCP) for deployment

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd customer-churn-mlops
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

5. **Initialize MLflow**
   ```bash
   mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns
   ```

### Running the Pipeline

1. **Data Collection and Preprocessing**
   ```bash
   python src/data/collect_data.py
   python src/data/preprocess_data.py
   ```

2. **Exploratory Data Analysis**
   ```bash
   jupyter notebook notebooks/01_eda.ipynb
   ```

3. **Feature Engineering**
   ```bash
   python src/features/build_features.py
   ```

4. **Model Training**
   ```bash
   python src/models/train_model.py
   ```

5. **Start the API**
   ```bash
   uvicorn src.api.main:app --reload
   ```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with the following variables:

```env
# Database
DATABASE_URL=postgresql://user:password@localhost:5432/churn_db

# Cloud Storage
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_S3_BUCKET=your-bucket-name

# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=churn_prediction

# API
API_HOST=0.0.0.0
API_PORT=8000
```

## 📊 Data Pipeline

### Data Sources
- Customer demographics
- Transaction history
- Customer service interactions
- Product usage patterns

### Feature Engineering
- Customer lifetime value
- Usage frequency metrics
- Support ticket patterns
- Payment behavior indicators

## 🤖 Model Training

### Algorithms Used
- Logistic Regression (baseline)
- Random Forest
- XGBoost
- LightGBM

### Hyperparameter Tuning
- Optuna for automated hyperparameter optimization
- Cross-validation with stratified sampling
- Feature importance analysis

### Model Evaluation
- Precision, Recall, F1-Score
- ROC-AUC and PR-AUC
- Confusion Matrix
- Feature Importance

## 🚀 Deployment

### Docker Deployment

1. **Build the image**
   ```bash
   docker build -t churn-prediction-api .
   ```

2. **Run with Docker Compose**
   ```bash
   docker-compose up -d
   ```

### Cloud Deployment

#### AWS
```bash
# Deploy to AWS ECS
./scripts/deploy_aws.sh
```

#### Azure
```bash
# Deploy to Azure Container Instances
./scripts/deploy_azure.sh
```

#### Google Cloud
```bash
# Deploy to Google Cloud Run
./scripts/deploy_gcp.sh
```

## 📈 Monitoring

### Model Performance Monitoring
- Data drift detection
- Model performance degradation
- Prediction distribution monitoring

### Infrastructure Monitoring
- API response times
- Error rates
- Resource utilization

### Business Metrics
- Churn prediction accuracy
- False positive/negative rates
- Business impact metrics

## 🧪 Testing

### Unit Tests
```bash
pytest tests/unit/
```

### Integration Tests
```bash
pytest tests/integration/
```

### Load Testing
```bash
python scripts/load_test.py
```

## 📋 CI/CD Pipeline

The project includes GitHub Actions workflows for:

- **Code Quality**: Linting, formatting, type checking
- **Testing**: Unit tests, integration tests
- **Security**: Dependency scanning, secret detection
- **Deployment**: Automated deployment to staging and production
- **Model Validation**: Automated model performance checks

## 📚 API Documentation

Once the API is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### API Endpoints

- `POST /predict` - Make predictions
- `GET /health` - Health check
- `GET /metrics` - Model metrics
- `POST /retrain` - Trigger model retraining

## 🔍 Monitoring Dashboard

Access the monitoring dashboard at:
- **MLflow UI**: http://localhost:5000
- **Evidently Dashboard**: http://localhost:8080

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For questions and support:
- Create an issue in the repository
- Check the documentation in the `docs/` folder
- Review the troubleshooting guide

## 🎯 Next Steps

- [ ] Implement A/B testing framework
- [ ] Add real-time feature store
- [ ] Integrate with data lake
- [ ] Implement model versioning strategy
- [ ] Add automated retraining pipeline

