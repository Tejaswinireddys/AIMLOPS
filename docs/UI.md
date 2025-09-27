# UI Components Documentation

This document provides comprehensive information about the UI components available in the MLOps project.

## 🎯 **UI Components Overview**

The MLOps project includes several UI components for different aspects of the machine learning lifecycle:

### **1. Main Dashboard** (`src/ui/dashboard.py`)
- **Purpose**: Central monitoring and analytics dashboard
- **URL**: `http://localhost:8501`
- **Features**:
  - Model performance monitoring
  - Data drift detection
  - Prediction analytics
  - System health monitoring
  - Real-time metrics

### **2. Model Explorer** (`src/ui/model_explorer.py`)
- **Purpose**: Model analysis and comparison interface
- **URL**: `http://localhost:8502`
- **Features**:
  - Model comparison and selection
  - Hyperparameter analysis
  - Feature importance visualization
  - Model performance comparison
  - Optimization history

### **3. Data Explorer** (`src/ui/data_explorer.py`)
- **Purpose**: Data exploration and analysis interface
- **URL**: `http://localhost:8503`
- **Features**:
  - Data exploration and visualization
  - Data quality analysis
  - Feature distribution analysis
  - Data preprocessing pipeline
  - Interactive EDA

## 🚀 **Getting Started**

### **Prerequisites**

```bash
# Install UI dependencies
pip install streamlit plotly seaborn matplotlib

# Or install all requirements
pip install -r requirements.txt
```

### **Starting UI Components**

#### **1. Start Individual Components**

```bash
# Start main dashboard
python scripts/start_ui.py dashboard

# Start model explorer
python scripts/start_ui.py model-explorer

# Start data explorer
python scripts/start_ui.py data-explorer
```

#### **2. Start All Components**

```bash
# Start all UI components
python scripts/start_ui.py all
```

#### **3. Manual Start**

```bash
# Start dashboard manually
streamlit run src/ui/dashboard.py --server.port 8501

# Start model explorer manually
streamlit run src/ui/model_explorer.py --server.port 8502

# Start data explorer manually
streamlit run src/ui/data_explorer.py --server.port 8503
```

## 📊 **Main Dashboard Features**

### **Overview Page**
- **Key Metrics**: Model status, predictions, accuracy, response time
- **Recent Activity**: Predictions over time, accuracy trends
- **Real-time Monitoring**: Live system status

### **Model Performance Page**
- **Confusion Matrix**: Visual model performance
- **ROC Curve**: Model discrimination ability
- **Model Metrics**: Accuracy, precision, recall, F1-score
- **Feature Importance**: Key features driving predictions

### **Data Drift Page**
- **Drift Detection**: Overall drift status
- **Feature-level Drift**: Individual feature drift analysis
- **Distribution Comparison**: Reference vs current data
- **Drift Alerts**: Real-time drift notifications

### **Predictions Page**
- **Prediction Form**: Interactive customer data input
- **Risk Analysis**: Churn probability and risk factors
- **Prediction History**: Recent predictions and trends
- **Batch Predictions**: Multiple customer analysis

### **System Health Page**
- **Component Status**: API, database, MLflow, Redis status
- **Performance Metrics**: CPU, memory, disk usage
- **Response Time**: API performance monitoring
- **Alerts**: System alerts and notifications

## 🔍 **Model Explorer Features**

### **Model Comparison**
- **Performance Metrics**: Side-by-side model comparison
- **Training vs Prediction Time**: Efficiency analysis
- **Model Selection**: Best model identification

### **Hyperparameter Analysis**
- **Parameter Importance**: Key hyperparameters
- **Optimization History**: Training progress
- **Best Parameters**: Optimal configurations

### **Feature Importance**
- **Feature Ranking**: Most important features
- **Model Comparison**: Feature importance across models
- **Correlation Analysis**: Feature-target relationships

### **Performance Over Time**
- **Trend Analysis**: Model performance evolution
- **Model Comparison**: Performance comparison over time
- **Statistical Summary**: Performance statistics

## 📊 **Data Explorer Features**

### **Data Overview**
- **Basic Info**: Records, features, missing values
- **Data Types**: Type distribution
- **Data Preview**: First few rows
- **Statistics**: Descriptive statistics

### **Data Quality Analysis**
- **Missing Values**: Missing data analysis
- **Duplicate Detection**: Duplicate row analysis
- **Quality Score**: Overall data quality
- **Quality Breakdown**: Detailed quality metrics

### **Feature Analysis**
- **Distribution Plots**: Feature distributions
- **Correlation Matrix**: Feature relationships
- **Feature Importance**: Target correlation
- **Statistical Analysis**: Feature statistics

### **Preprocessing Pipeline**
- **Preprocessing Steps**: Data transformation steps
- **Applied Transformations**: Actual preprocessing
- **Results Preview**: Processed data
- **Quality Validation**: Preprocessing validation

### **Exploratory Data Analysis**
- **Target Distribution**: Churn rate analysis
- **Feature Relationships**: Feature interactions
- **Categorical Analysis**: Category analysis
- **Statistical Summary**: Comprehensive statistics

## 🔧 **Configuration**

### **Dashboard Configuration**

```python
# Dashboard settings
DASHBOARD_CONFIG = {
    "api_url": "http://localhost:8000",
    "refresh_interval": 30,  # seconds
    "max_predictions": 1000,
    "drift_threshold": 0.05
}
```

### **Model Explorer Configuration**

```python
# Model explorer settings
MODEL_EXPLORER_CONFIG = {
    "models": ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"],
    "metrics": ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
    "date_ranges": ["Last 7 days", "Last 30 days", "Last 90 days", "All time"]
}
```

### **Data Explorer Configuration**

```python
# Data explorer settings
DATA_EXPLORER_CONFIG = {
    "sample_sizes": [100, 500, 1000, 5000, 10000],
    "data_sources": ["Synthetic Data", "Upload CSV", "Sample Dataset"],
    "analysis_types": ["Overview", "Data Quality", "Feature Analysis", "Preprocessing", "EDA"]
}
```

## 🎨 **Customization**

### **Themes and Styling**

```python
# Custom theme
st.set_page_config(
    page_title="MLOps Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2rem;
        color: #1f77b4;
        text-align: center;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
    }
</style>""", unsafe_allow_html=True)
```

### **Custom Components**

```python
# Custom metric card
def render_metric_card(title, value, delta=None):
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.metric(title, value, delta)
```

## 🔌 **API Integration**

### **API Endpoints Used**

- **Health Check**: `GET /health`
- **Model Info**: `GET /model/info`
- **Predictions**: `POST /predict`
- **Batch Predictions**: `POST /predict/batch`
- **Metrics**: `GET /metrics`

### **Error Handling**

```python
try:
    response = requests.get(f"{self.api_url}/health", timeout=5)
    if response.status_code == 200:
        st.success("✅ API Online")
    else:
        st.error("❌ API Error")
except:
    st.error("❌ API Offline")
```

## 📱 **Responsive Design**

### **Layout Configuration**

```python
# Wide layout for dashboards
st.set_page_config(layout="wide")

# Column layouts
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Metric 1", "Value 1")
```

### **Mobile Optimization**

- **Responsive charts**: Plotly charts adapt to screen size
- **Collapsible sections**: Sidebar navigation
- **Touch-friendly**: Large buttons and inputs

## 🚀 **Deployment**

### **Docker Deployment**

```dockerfile
# Add to Dockerfile
RUN pip install streamlit plotly seaborn matplotlib

# Expose ports
EXPOSE 8501 8502 8503
```

### **Docker Compose**

```yaml
# Add to docker-compose.yml
services:
  dashboard:
    build: .
    ports:
      - "8501:8501"
    command: streamlit run src/ui/dashboard.py --server.port 8501
    depends_on:
      - api
      - mlflow
```

### **Cloud Deployment**

```bash
# Deploy to cloud
streamlit run src/ui/dashboard.py --server.port 8501 --server.address 0.0.0.0
```

## 🔒 **Security**

### **Authentication**

```python
# Add authentication
def check_password():
    return st.sidebar.text_input("Password", type="password") == "your_password"

if not check_password():
    st.stop()
```

### **Data Privacy**

- **No data storage**: UI doesn't store sensitive data
- **Secure connections**: HTTPS for production
- **Input validation**: All inputs are validated

## 📈 **Performance**

### **Optimization Tips**

1. **Lazy Loading**: Load data only when needed
2. **Caching**: Cache expensive computations
3. **Pagination**: Limit data display
4. **Async Operations**: Non-blocking API calls

### **Monitoring**

```python
# Performance monitoring
import time

start_time = time.time()
# Your code here
execution_time = time.time() - start_time
st.text(f"Execution time: {execution_time:.2f}s")
```

## 🐛 **Troubleshooting**

### **Common Issues**

1. **Port conflicts**: Use different ports for each component
2. **API connection**: Ensure API is running
3. **Dependencies**: Install all required packages
4. **Memory issues**: Reduce sample sizes

### **Debug Mode**

```bash
# Run with debug mode
streamlit run src/ui/dashboard.py --server.port 8501 --logger.level debug
```

## 📚 **Resources**

### **Documentation**

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Plotly Documentation](https://plotly.com/python/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)

### **Examples**

- **Dashboard Examples**: `src/ui/dashboard.py`
- **Model Explorer Examples**: `src/ui/model_explorer.py`
- **Data Explorer Examples**: `src/ui/data_explorer.py`

## 🤝 **Contributing**

### **Adding New Features**

1. **Create new UI component**: Add to `src/ui/`
2. **Update launcher**: Add to `scripts/start_ui.py`
3. **Update documentation**: Add to this file
4. **Test thoroughly**: Ensure all features work

### **UI Guidelines**

1. **Consistent styling**: Use same theme across components
2. **Responsive design**: Ensure mobile compatibility
3. **Error handling**: Handle all error cases
4. **Performance**: Optimize for speed

## 🎯 **Best Practices**

### **UI Design**

1. **Clear navigation**: Easy to find features
2. **Consistent layout**: Same structure across pages
3. **Informative feedback**: Clear status messages
4. **Intuitive controls**: Easy to use interface

### **Code Organization**

1. **Modular design**: Separate concerns
2. **Reusable components**: Share common elements
3. **Clean code**: Well-documented functions
4. **Error handling**: Robust error management

This comprehensive UI suite provides a complete interface for managing and monitoring your MLOps pipeline! 🚀

