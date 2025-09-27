"""
Model Explorer UI for the MLOps project.

This module provides a Streamlit-based interface for:
- Model comparison and selection
- Hyperparameter analysis
- Feature importance visualization
- Model performance comparison
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
from datetime import datetime
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))


class ModelExplorer:
    """Streamlit interface for model exploration and analysis."""
    
    def __init__(self):
        self.api_url = "http://localhost:8000"
        
    def run(self):
        """Run the model explorer."""
        st.set_page_config(
            page_title="Model Explorer",
            page_icon="🔍",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Sidebar
        self.render_sidebar()
        
        # Main content
        self.render_main_content()
    
    def render_sidebar(self):
        """Render the sidebar."""
        st.sidebar.title("🔍 Model Explorer")
        
        # Model selection
        model_type = st.sidebar.selectbox(
            "Model Type",
            ["All", "Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]
        )
        
        # Date range
        date_range = st.sidebar.selectbox(
            "Date Range",
            ["Last 7 days", "Last 30 days", "Last 90 days", "All time"]
        )
        
        # Metrics selection
        metrics = st.sidebar.multiselect(
            "Metrics to Display",
            ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"],
            default=["Accuracy", "F1-Score", "ROC-AUC"]
        )
        
        return model_type, date_range, metrics
    
    def render_main_content(self):
        """Render main content."""
        st.title("🔍 Model Explorer")
        
        # Model comparison
        self.render_model_comparison()
        
        # Hyperparameter analysis
        self.render_hyperparameter_analysis()
        
        # Feature importance
        self.render_feature_importance()
        
        # Model performance over time
        self.render_performance_over_time()
    
    def render_model_comparison(self):
        """Render model comparison section."""
        st.subheader("📊 Model Comparison")
        
        # Sample model comparison data
        models_data = {
            'Model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM'],
            'Accuracy': [0.875, 0.892, 0.901, 0.898],
            'Precision': [0.82, 0.85, 0.87, 0.86],
            'Recall': [0.78, 0.81, 0.83, 0.82],
            'F1-Score': [0.80, 0.83, 0.85, 0.84],
            'ROC-AUC': [0.89, 0.91, 0.93, 0.92],
            'Training_Time': [0.5, 2.1, 1.8, 1.2],
            'Prediction_Time': [0.001, 0.005, 0.003, 0.002]
        }
        
        df_models = pd.DataFrame(models_data)
        
        # Display metrics table
        st.dataframe(df_models, use_container_width=True)
        
        # Model performance visualization
        col1, col2 = st.columns(2)
        
        with col1:
            # Accuracy comparison
            fig = px.bar(df_models, x='Model', y='Accuracy', title='Model Accuracy Comparison')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # ROC-AUC comparison
            fig = px.bar(df_models, x='Model', y='ROC-AUC', title='ROC-AUC Comparison')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        # Training vs Prediction time
        fig = px.scatter(df_models, x='Training_Time', y='Prediction_Time', 
                        size='Accuracy', hover_data=['Model'],
                        title='Training vs Prediction Time (size = Accuracy)')
        st.plotly_chart(fig, use_container_width=True)
    
    def render_hyperparameter_analysis(self):
        """Render hyperparameter analysis section."""
        st.subheader("⚙️ Hyperparameter Analysis")
        
        # Hyperparameter importance
        st.subheader("🎯 Hyperparameter Importance")
        
        # Sample hyperparameter data
        hyperparams_data = {
            'Model': ['Logistic Regression', 'Logistic Regression', 'Random Forest', 'Random Forest', 'XGBoost', 'XGBoost'],
            'Parameter': ['C', 'penalty', 'n_estimators', 'max_depth', 'learning_rate', 'max_depth'],
            'Importance': [0.35, 0.25, 0.40, 0.30, 0.45, 0.35],
            'Best_Value': [1.0, 'l2', 100, 10, 0.1, 6]
        }
        
        df_hyperparams = pd.DataFrame(hyperparams_data)
        
        # Hyperparameter importance by model
        fig = px.bar(df_hyperparams, x='Parameter', y='Importance', color='Model',
                    title='Hyperparameter Importance by Model')
        st.plotly_chart(fig, use_container_width=True)
        
        # Hyperparameter optimization history
        st.subheader("📈 Optimization History")
        
        # Sample optimization data
        optimization_data = {
            'Iteration': range(1, 51),
            'Score': np.random.normal(0.85, 0.05, 50).cumsum() / np.arange(1, 51),
            'Model': np.random.choice(['LR', 'RF', 'XGB', 'LGB'], 50)
        }
        
        df_optimization = pd.DataFrame(optimization_data)
        
        fig = px.line(df_optimization, x='Iteration', y='Score', color='Model',
                     title='Hyperparameter Optimization Progress')
        st.plotly_chart(fig, use_container_width=True)
        
        # Best hyperparameters
        st.subheader("🏆 Best Hyperparameters")
        
        best_params = {
            'Model': ['Logistic Regression', 'Random Forest', 'XGBoost', 'LightGBM'],
            'Best_Score': [0.875, 0.892, 0.901, 0.898],
            'Parameters': [
                'C=1.0, penalty=l2',
                'n_estimators=100, max_depth=10',
                'learning_rate=0.1, max_depth=6',
                'learning_rate=0.1, num_leaves=31'
            ]
        }
        
        df_best = pd.DataFrame(best_params)
        st.dataframe(df_best, use_container_width=True)
    
    def render_feature_importance(self):
        """Render feature importance section."""
        st.subheader("🔍 Feature Importance Analysis")
        
        # Feature importance by model
        features = ['tenure_months', 'monthly_charges', 'contract_type', 'payment_method', 
                  'support_tickets', 'age', 'income', 'internet_service']
        
        importance_data = {
            'Feature': features * 4,
            'Model': ['Logistic Regression'] * len(features) + ['Random Forest'] * len(features) + 
                    ['XGBoost'] * len(features) + ['LightGBM'] * len(features),
            'Importance': [0.25, 0.20, 0.18, 0.15, 0.12, 0.10, 0.08, 0.05] * 4
        }
        
        df_importance = pd.DataFrame(importance_data)
        
        # Feature importance comparison
        fig = px.bar(df_importance, x='Feature', y='Importance', color='Model',
                    title='Feature Importance by Model')
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance heatmap
        pivot_data = df_importance.pivot(index='Feature', columns='Model', values='Importance')
        
        fig = px.imshow(pivot_data, text_auto=True, aspect="auto",
                       title='Feature Importance Heatmap')
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature correlation with target
        st.subheader("📊 Feature Correlation with Target")
        
        correlation_data = {
            'Feature': features,
            'Correlation': [0.45, -0.38, 0.32, -0.28, 0.25, -0.15, -0.12, 0.08]
        }
        
        df_correlation = pd.DataFrame(correlation_data)
        
        fig = px.bar(df_correlation, x='Feature', y='Correlation',
                    title='Feature Correlation with Churn')
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    
    def render_performance_over_time(self):
        """Render performance over time section."""
        st.subheader("📈 Model Performance Over Time")
        
        # Performance metrics over time
        dates = pd.date_range(start=datetime.now() - pd.Timedelta(days=30), 
                             end=datetime.now(), freq='D')
        
        performance_data = {
            'Date': dates,
            'Accuracy': np.random.normal(0.85, 0.05, len(dates)),
            'Precision': np.random.normal(0.82, 0.05, len(dates)),
            'Recall': np.random.normal(0.78, 0.05, len(dates)),
            'F1-Score': np.random.normal(0.80, 0.05, len(dates))
        }
        
        df_performance = pd.DataFrame(performance_data)
        
        # Performance trends
        fig = px.line(df_performance, x='Date', y=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                     title='Model Performance Over Time')
        st.plotly_chart(fig, use_container_width=True)
        
        # Model comparison over time
        st.subheader("🔄 Model Comparison Over Time")
        
        model_comparison_data = {
            'Date': dates,
            'Logistic_Regression': np.random.normal(0.85, 0.05, len(dates)),
            'Random_Forest': np.random.normal(0.89, 0.05, len(dates)),
            'XGBoost': np.random.normal(0.90, 0.05, len(dates)),
            'LightGBM': np.random.normal(0.88, 0.05, len(dates))
        }
        
        df_comparison = pd.DataFrame(model_comparison_data)
        
        fig = px.line(df_comparison, x='Date', y=['Logistic_Regression', 'Random_Forest', 'XGBoost', 'LightGBM'],
                     title='Model Performance Comparison Over Time')
        st.plotly_chart(fig, use_container_width=True)
        
        # Performance statistics
        st.subheader("📊 Performance Statistics")
        
        stats_data = {
            'Metric': ['Mean Accuracy', 'Std Accuracy', 'Min Accuracy', 'Max Accuracy'],
            'Value': [df_performance['Accuracy'].mean(), df_performance['Accuracy'].std(),
                     df_performance['Accuracy'].min(), df_performance['Accuracy'].max()]
        }
        
        df_stats = pd.DataFrame(stats_data)
        st.dataframe(df_stats, use_container_width=True)


def main():
    """Main function to run the model explorer."""
    explorer = ModelExplorer()
    explorer.run()


if __name__ == "__main__":
    main()

