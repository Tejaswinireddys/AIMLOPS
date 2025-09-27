"""
Web Dashboard for the MLOps project.

This module provides a Streamlit-based dashboard for:
- Model performance monitoring
- Data drift detection
- Prediction analytics
- System health monitoring
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
from datetime import datetime, timedelta
import time
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from monitoring.metrics import MetricsCollector
from monitoring.drift_detection import DriftDetector


class MLOPsDashboard:
    """Streamlit dashboard for MLOps monitoring."""
    
    def __init__(self):
        self.api_url = "http://localhost:8000"
        self.metrics_collector = MetricsCollector()
        
    def run(self):
        """Run the Streamlit dashboard."""
        st.set_page_config(
            page_title="MLOps Dashboard",
            page_icon="🤖",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Sidebar
        self.render_sidebar()
        
        # Main content
        self.render_main_content()
    
    def render_sidebar(self):
        """Render the sidebar."""
        st.sidebar.title("🤖 MLOps Dashboard")
        
        # Navigation
        page = st.sidebar.selectbox(
            "Select Page",
            ["Overview", "Model Performance", "Data Drift", "Predictions", "System Health"]
        )
        
        # API Status
        self.render_api_status()
        
        # Quick Stats
        self.render_quick_stats()
        
        return page
    
    def render_api_status(self):
        """Render API status in sidebar."""
        st.sidebar.markdown("### 🔌 API Status")
        
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            if response.status_code == 200:
                st.sidebar.success("✅ API Online")
                data = response.json()
                st.sidebar.text(f"Model: {'✅ Loaded' if data.get('model_loaded') else '❌ Not Loaded'}")
                st.sidebar.text(f"Version: {data.get('model_version', 'Unknown')}")
            else:
                st.sidebar.error("❌ API Error")
        except:
            st.sidebar.error("❌ API Offline")
    
    def render_quick_stats(self):
        """Render quick statistics."""
        st.sidebar.markdown("### 📊 Quick Stats")
        
        try:
            response = requests.get(f"{self.api_url}/metrics", timeout=5)
            if response.status_code == 200:
                metrics = response.json()
                st.sidebar.metric("Total Predictions", metrics.get('total_predictions', 0))
                st.sidebar.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
                st.sidebar.metric("Avg Response Time", f"{metrics.get('response_time_avg', 0):.3f}s")
                st.sidebar.metric("Error Rate", f"{metrics.get('error_rate', 0):.2%}")
        except:
            st.sidebar.text("Metrics unavailable")
    
    def render_main_content(self):
        """Render main content based on selected page."""
        page = st.sidebar.selectbox(
            "Select Page",
            ["Overview", "Model Performance", "Data Drift", "Predictions", "System Health"]
        )
        
        if page == "Overview":
            self.render_overview()
        elif page == "Model Performance":
            self.render_model_performance()
        elif page == "Data Drift":
            self.render_data_drift()
        elif page == "Predictions":
            self.render_predictions()
        elif page == "System Health":
            self.render_system_health()
    
    def render_overview(self):
        """Render overview page."""
        st.title("🎯 MLOps Dashboard Overview")
        
        # Key Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Model Status", "✅ Active", "🟢")
        
        with col2:
            st.metric("Predictions Today", "1,234", "↗️ +12%")
        
        with col3:
            st.metric("Accuracy", "87.5%", "↗️ +2.1%")
        
        with col4:
            st.metric("Response Time", "0.045s", "↘️ -0.01s")
        
        # Recent Activity
        st.subheader("📈 Recent Activity")
        
        # Create sample data for demonstration
        dates = pd.date_range(start=datetime.now() - timedelta(days=7), end=datetime.now(), freq='H')
        predictions = np.random.poisson(50, len(dates))
        accuracy = np.random.normal(0.85, 0.05, len(dates))
        
        df = pd.DataFrame({
            'timestamp': dates,
            'predictions': predictions,
            'accuracy': accuracy
        })
        
        # Predictions over time
        fig = px.line(df, x='timestamp', y='predictions', title='Predictions Over Time')
        st.plotly_chart(fig, use_container_width=True)
        
        # Accuracy over time
        fig = px.line(df, x='timestamp', y='accuracy', title='Model Accuracy Over Time')
        st.plotly_chart(fig, use_container_width=True)
    
    def render_model_performance(self):
        """Render model performance page."""
        st.title("📊 Model Performance")
        
        # Performance Metrics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Confusion Matrix")
            # Create sample confusion matrix
            cm = np.array([[850, 50], [75, 25]])
            fig = px.imshow(cm, text_auto=True, aspect="auto", 
                          labels=dict(x="Predicted", y="Actual"),
                          title="Confusion Matrix")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("ROC Curve")
            # Create sample ROC curve
            fpr = np.linspace(0, 1, 100)
            tpr = np.sqrt(fpr)  # Sample ROC curve
            fig = px.line(x=fpr, y=tpr, title="ROC Curve")
            fig.add_shape(type="line", line=dict(dash="dash"), x0=0, x1=1, y0=0, y1=1)
            st.plotly_chart(fig, use_container_width=True)
        
        # Model Metrics
        st.subheader("📈 Model Metrics")
        
        metrics_data = {
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            'Value': [0.875, 0.82, 0.78, 0.80, 0.89],
            'Threshold': [0.5, 0.5, 0.5, 0.5, 0.5]
        }
        
        df_metrics = pd.DataFrame(metrics_data)
        st.dataframe(df_metrics, use_container_width=True)
        
        # Feature Importance
        st.subheader("🔍 Feature Importance")
        
        # Sample feature importance
        features = ['tenure_months', 'monthly_charges', 'contract_type', 'payment_method', 'support_tickets']
        importance = [0.25, 0.20, 0.18, 0.15, 0.12]
        
        fig = px.bar(x=importance, y=features, orientation='h', title="Feature Importance")
        st.plotly_chart(fig, use_container_width=True)
    
    def render_data_drift(self):
        """Render data drift page."""
        st.title("🌊 Data Drift Detection")
        
        # Drift Status
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Overall Drift", "🟡 Warning", "2 features")
        
        with col2:
            st.metric("Concept Drift", "🟢 Normal", "0.05")
        
        with col3:
            st.metric("Data Quality", "🟢 Good", "98.5%")
        
        # Drift Detection Results
        st.subheader("📊 Drift Detection Results")
        
        # Sample drift data
        drift_data = {
            'Feature': ['age', 'income', 'tenure_months', 'monthly_charges', 'support_tickets'],
            'Drift_Detected': [False, True, False, True, False],
            'P_Value': [0.15, 0.02, 0.08, 0.01, 0.12],
            'Drift_Score': [0.05, 0.25, 0.08, 0.30, 0.06]
        }
        
        df_drift = pd.DataFrame(drift_data)
        
        # Color code based on drift detection
        def highlight_drift(row):
            if row['Drift_Detected']:
                return ['background-color: #ffcccc'] * len(row)
            else:
                return ['background-color: #ccffcc'] * len(row)
        
        st.dataframe(df_drift.style.apply(highlight_drift, axis=1), use_container_width=True)
        
        # Drift Visualization
        st.subheader("📈 Feature Distribution Comparison")
        
        # Sample distribution comparison
        feature = st.selectbox("Select Feature", ['age', 'income', 'tenure_months', 'monthly_charges'])
        
        # Generate sample data
        np.random.seed(42)
        reference_data = np.random.normal(45, 15, 1000)
        current_data = np.random.normal(47, 16, 1000)  # Slightly different distribution
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=reference_data, name='Reference', opacity=0.7))
        fig.add_trace(go.Histogram(x=current_data, name='Current', opacity=0.7))
        fig.update_layout(title=f"{feature} Distribution Comparison", barmode='overlay')
        
        st.plotly_chart(fig, use_container_width=True)
    
    def render_predictions(self):
        """Render predictions page."""
        st.title("🔮 Prediction Analytics")
        
        # Prediction Form
        st.subheader("🎯 Make a Prediction")
        
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            
            with col1:
                customer_id = st.text_input("Customer ID", value="CUST_001")
                age = st.number_input("Age", min_value=18, max_value=100, value=45)
                gender = st.selectbox("Gender", ["Male", "Female"])
                education = st.selectbox("Education", ["High School", "Bachelor", "Master", "PhD"])
                marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
                income = st.number_input("Income", min_value=0, value=75000)
                tenure_months = st.number_input("Tenure (months)", min_value=0, value=24)
            
            with col2:
                contract_type = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer", "Credit card"])
                monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=85.0)
                support_tickets = st.number_input("Support Tickets", min_value=0, value=2)
            
            submitted = st.form_submit_button("Predict Churn")
            
            if submitted:
                # Make prediction
                customer_data = {
                    "customer_id": customer_id,
                    "age": age,
                    "gender": gender,
                    "education": education,
                    "marital_status": marital_status,
                    "income": income,
                    "tenure_months": tenure_months,
                    "contract_type": contract_type,
                    "internet_service": internet_service,
                    "phone_service": phone_service,
                    "multiple_lines": "Yes",
                    "online_security": "Yes",
                    "online_backup": "No",
                    "device_protection": "Yes",
                    "tech_support": "No",
                    "streaming_tv": "Yes",
                    "streaming_movies": "Yes",
                    "payment_method": payment_method,
                    "paperless_billing": "Yes",
                    "monthly_charges": monthly_charges,
                    "total_charges": monthly_charges * tenure_months,
                    "calls_made": 45,
                    "calls_duration": 180.5,
                    "data_usage_gb": 25.5,
                    "support_tickets": support_tickets,
                    "last_interaction_days": 15
                }
                
                try:
                    response = requests.post(f"{self.api_url}/predict", json=customer_data, timeout=10)
                    if response.status_code == 200:
                        result = response.json()
                        
                        # Display results
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("Churn Probability", f"{result['churn_probability']:.2%}")
                        
                        with col2:
                            prediction = "🔴 High Risk" if result['churn_prediction'] else "🟢 Low Risk"
                            st.metric("Prediction", prediction)
                        
                        with col3:
                            st.metric("Confidence", f"{result['confidence']:.2%}")
                        
                        # Risk factors
                        st.subheader("🎯 Risk Analysis")
                        
                        if result['churn_prediction']:
                            st.warning("⚠️ This customer is at high risk of churning!")
                            st.info("💡 Recommended actions: Retention campaign, special offers, personalized service")
                        else:
                            st.success("✅ This customer is at low risk of churning")
                            st.info("💡 Recommended actions: Upselling opportunities, loyalty programs")
                    
                    else:
                        st.error("❌ Prediction failed. Please check the API connection.")
                
                except Exception as e:
                    st.error(f"❌ Error making prediction: {str(e)}")
        
        # Prediction History
        st.subheader("📊 Recent Predictions")
        
        # Sample prediction history
        prediction_history = pd.DataFrame({
            'timestamp': pd.date_range(start=datetime.now() - timedelta(hours=24), periods=100, freq='H'),
            'customer_id': [f'CUST_{i:03d}' for i in range(100)],
            'churn_probability': np.random.beta(2, 5, 100),
            'prediction': np.random.choice([True, False], 100, p=[0.3, 0.7])
        })
        
        # Filter by time range
        time_range = st.selectbox("Time Range", ["Last 24 hours", "Last 7 days", "Last 30 days"])
        
        if time_range == "Last 24 hours":
            filtered_data = prediction_history
        elif time_range == "Last 7 days":
            filtered_data = prediction_history[prediction_history['timestamp'] >= datetime.now() - timedelta(days=7)]
        else:
            filtered_data = prediction_history[prediction_history['timestamp'] >= datetime.now() - timedelta(days=30)]
        
        st.dataframe(filtered_data, use_container_width=True)
        
        # Prediction trends
        st.subheader("📈 Prediction Trends")
        
        # Group by hour and calculate metrics
        hourly_data = filtered_data.groupby(filtered_data['timestamp'].dt.hour).agg({
            'churn_probability': 'mean',
            'prediction': 'sum'
        }).reset_index()
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(x=hourly_data['timestamp'], y=hourly_data['churn_probability'], 
                                name='Avg Probability', line=dict(color='blue')))
        fig.add_trace(go.Scatter(x=hourly_data['timestamp'], y=hourly_data['prediction'], 
                                name='High Risk Count', line=dict(color='red')), secondary_y=True)
        
        fig.update_layout(title="Prediction Trends by Hour")
        st.plotly_chart(fig, use_container_width=True)
    
    def render_system_health(self):
        """Render system health page."""
        st.title("🏥 System Health")
        
        # System Metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("CPU Usage", "45%", "↗️ +5%")
        
        with col2:
            st.metric("Memory Usage", "67%", "↗️ +2%")
        
        with col3:
            st.metric("Disk Usage", "23%", "↘️ -1%")
        
        with col4:
            st.metric("Network I/O", "125 MB/s", "↗️ +10 MB/s")
        
        # System Health Status
        st.subheader("🔍 Component Status")
        
        components = [
            {"name": "API Server", "status": "🟢 Healthy", "uptime": "99.9%"},
            {"name": "Database", "status": "🟢 Healthy", "uptime": "99.8%"},
            {"name": "MLflow", "status": "🟢 Healthy", "uptime": "99.7%"},
            {"name": "Redis Cache", "status": "🟡 Warning", "uptime": "95.2%"},
            {"name": "Monitoring", "status": "🟢 Healthy", "uptime": "99.5%"}
        ]
        
        for component in components:
            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                st.text(component["name"])
            with col2:
                st.text(component["status"])
            with col3:
                st.text(component["uptime"])
        
        # Performance Metrics
        st.subheader("📊 Performance Metrics")
        
        # Sample performance data
        time_points = pd.date_range(start=datetime.now() - timedelta(hours=24), periods=24, freq='H')
        performance_data = pd.DataFrame({
            'timestamp': time_points,
            'response_time': np.random.normal(0.05, 0.01, 24),
            'throughput': np.random.poisson(100, 24),
            'error_rate': np.random.beta(1, 99, 24)
        })
        
        # Response time
        fig = px.line(performance_data, x='timestamp', y='response_time', title='Response Time Over Time')
        st.plotly_chart(fig, use_container_width=True)
        
        # Throughput
        fig = px.bar(performance_data, x='timestamp', y='throughput', title='Request Throughput')
        st.plotly_chart(fig, use_container_width=True)
        
        # Error rate
        fig = px.line(performance_data, x='timestamp', y='error_rate', title='Error Rate Over Time')
        st.plotly_chart(fig, use_container_width=True)
        
        # Alerts
        st.subheader("🚨 Recent Alerts")
        
        alerts = [
            {"time": "2 hours ago", "level": "Warning", "message": "High memory usage detected"},
            {"time": "4 hours ago", "level": "Info", "message": "Model retraining completed"},
            {"time": "6 hours ago", "level": "Warning", "message": "Data drift detected in feature 'income'"},
            {"time": "8 hours ago", "level": "Info", "message": "New model version deployed"}
        ]
        
        for alert in alerts:
            if alert["level"] == "Warning":
                st.warning(f"⚠️ {alert['time']}: {alert['message']}")
            elif alert["level"] == "Error":
                st.error(f"❌ {alert['time']}: {alert['message']}")
            else:
                st.info(f"ℹ️ {alert['time']}: {alert['message']}")


def main():
    """Main function to run the dashboard."""
    dashboard = MLOPsDashboard()
    dashboard.run()


if __name__ == "__main__":
    main()

