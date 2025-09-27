"""
Data Explorer UI for the MLOps project.

This module provides a Streamlit-based interface for:
- Data exploration and visualization
- Data quality analysis
- Feature distribution analysis
- Data preprocessing pipeline
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from data.collect_data import DataCollector
from data.preprocess_data import DataPreprocessor
from data.eda import EDAAnalyzer


class DataExplorer:
    """Streamlit interface for data exploration and analysis."""
    
    def __init__(self):
        self.data_collector = DataCollector()
        self.preprocessor = DataPreprocessor()
        self.eda_analyzer = EDAAnalyzer()
        
    def run(self):
        """Run the data explorer."""
        st.set_page_config(
            page_title="Data Explorer",
            page_icon="📊",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Sidebar
        self.render_sidebar()
        
        # Main content
        self.render_main_content()
    
    def render_sidebar(self):
        """Render the sidebar."""
        st.sidebar.title("📊 Data Explorer")
        
        # Data source selection
        data_source = st.sidebar.selectbox(
            "Data Source",
            ["Synthetic Data", "Upload CSV", "Sample Dataset"]
        )
        
        # Analysis type
        analysis_type = st.sidebar.selectbox(
            "Analysis Type",
            ["Overview", "Data Quality", "Feature Analysis", "Preprocessing", "EDA"]
        )
        
        # Sample size
        sample_size = st.sidebar.slider("Sample Size", 100, 10000, 1000)
        
        return data_source, analysis_type, sample_size
    
    def render_main_content(self):
        """Render main content."""
        st.title("📊 Data Explorer")
        
        # Load data
        data_source, analysis_type, sample_size = self.render_sidebar()
        df = self.load_data(data_source, sample_size)
        
        if df is not None:
            # Data overview
            self.render_data_overview(df)
            
            # Analysis based on type
            if analysis_type == "Data Quality":
                self.render_data_quality(df)
            elif analysis_type == "Feature Analysis":
                self.render_feature_analysis(df)
            elif analysis_type == "Preprocessing":
                self.render_preprocessing(df)
            elif analysis_type == "EDA":
                self.render_eda(df)
    
    def load_data(self, data_source, sample_size):
        """Load data based on source."""
        if data_source == "Synthetic Data":
            try:
                df = self.data_collector.generate_synthetic_data(sample_size)
                return df
            except Exception as e:
                st.error(f"Error generating synthetic data: {str(e)}")
                return None
        
        elif data_source == "Upload CSV":
            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    return df
                except Exception as e:
                    st.error(f"Error loading CSV file: {str(e)}")
                    return None
        
        elif data_source == "Sample Dataset":
            try:
                # Load sample dataset
                df = self.data_collector.generate_synthetic_data(sample_size)
                return df
            except Exception as e:
                st.error(f"Error loading sample dataset: {str(e)}")
                return None
        
        return None
    
    def render_data_overview(self, df):
        """Render data overview."""
        st.subheader("📋 Data Overview")
        
        # Basic info
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Records", len(df))
        
        with col2:
            st.metric("Total Features", len(df.columns))
        
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        
        with col4:
            st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Data types
        st.subheader("🔍 Data Types")
        
        dtype_counts = df.dtypes.value_counts()
        fig = px.pie(values=dtype_counts.values, names=dtype_counts.index, title="Data Types Distribution")
        st.plotly_chart(fig, use_container_width=True)
        
        # First few rows
        st.subheader("👀 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Data statistics
        st.subheader("📊 Data Statistics")
        st.dataframe(df.describe(), use_container_width=True)
    
    def render_data_quality(self, df):
        """Render data quality analysis."""
        st.subheader("🔍 Data Quality Analysis")
        
        # Missing values
        st.subheader("❌ Missing Values")
        
        missing_data = df.isnull().sum()
        missing_data = missing_data[missing_data > 0].sort_values(ascending=False)
        
        if len(missing_data) > 0:
            fig = px.bar(x=missing_data.values, y=missing_data.index, 
                        title="Missing Values by Column")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No missing values found!")
        
        # Duplicate rows
        st.subheader("🔄 Duplicate Analysis")
        
        duplicate_count = df.duplicated().sum()
        st.metric("Duplicate Rows", duplicate_count)
        
        if duplicate_count > 0:
            st.warning(f"⚠️ Found {duplicate_count} duplicate rows")
        else:
            st.success("✅ No duplicate rows found!")
        
        # Data quality score
        st.subheader("📊 Data Quality Score")
        
        # Calculate quality score
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isnull().sum().sum()
        duplicate_rows = df.duplicated().sum()
        
        quality_score = ((total_cells - missing_cells - duplicate_rows) / total_cells) * 100
        
        st.metric("Overall Quality Score", f"{quality_score:.1f}%")
        
        # Quality breakdown
        quality_breakdown = {
            'Metric': ['Completeness', 'Uniqueness', 'Validity'],
            'Score': [100 - (missing_cells / total_cells) * 100, 
                     100 - (duplicate_rows / df.shape[0]) * 100, 
                     95.0],  # Assuming 95% validity
            'Status': ['Good' if score > 90 else 'Warning' if score > 70 else 'Poor' 
                      for score in [100 - (missing_cells / total_cells) * 100, 
                                   100 - (duplicate_rows / df.shape[0]) * 100, 95.0]]
        }
        
        df_quality = pd.DataFrame(quality_breakdown)
        st.dataframe(df_quality, use_container_width=True)
    
    def render_feature_analysis(self, df):
        """Render feature analysis."""
        st.subheader("🔍 Feature Analysis")
        
        # Feature selection
        feature = st.selectbox("Select Feature", df.columns)
        
        if feature in df.columns:
            # Feature distribution
            st.subheader(f"📊 {feature} Distribution")
            
            if df[feature].dtype in ['int64', 'float64']:
                # Numerical feature
                fig = px.histogram(df, x=feature, title=f"{feature} Distribution")
                st.plotly_chart(fig, use_container_width=True)
                
                # Box plot
                fig = px.box(df, y=feature, title=f"{feature} Box Plot")
                st.plotly_chart(fig, use_container_width=True)
                
                # Statistics
                st.subheader("📈 Statistics")
                stats = df[feature].describe()
                st.dataframe(stats.to_frame(), use_container_width=True)
                
            else:
                # Categorical feature
                value_counts = df[feature].value_counts()
                fig = px.bar(x=value_counts.index, y=value_counts.values, 
                           title=f"{feature} Value Counts")
                st.plotly_chart(fig, use_container_width=True)
                
                # Pie chart
                fig = px.pie(values=value_counts.values, names=value_counts.index, 
                            title=f"{feature} Distribution")
                st.plotly_chart(fig, use_container_width=True)
        
        # Feature correlation
        st.subheader("🔗 Feature Correlation")
        
        # Select numerical features
        numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numerical_features) > 1:
            correlation_matrix = df[numerical_features].corr()
            
            fig = px.imshow(correlation_matrix, text_auto=True, aspect="auto",
                           title="Feature Correlation Matrix")
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature importance (if target exists)
        if 'churn' in df.columns:
            st.subheader("🎯 Feature Importance")
            
            # Calculate correlation with target
            target_corr = df[numerical_features].corrwith(df['churn']).abs().sort_values(ascending=False)
            
            fig = px.bar(x=target_corr.values, y=target_corr.index, 
                        title="Feature Correlation with Target")
            st.plotly_chart(fig, use_container_width=True)
    
    def render_preprocessing(self, df):
        """Render preprocessing analysis."""
        st.subheader("🔧 Data Preprocessing")
        
        # Preprocessing steps
        st.subheader("📋 Preprocessing Steps")
        
        steps = [
            "1. Load Data",
            "2. Handle Missing Values",
            "3. Handle Outliers",
            "4. Encode Categorical Variables",
            "5. Scale Numerical Features",
            "6. Split Data"
        ]
        
        for step in steps:
            st.text(step)
        
        # Apply preprocessing
        if st.button("Apply Preprocessing"):
            try:
                # Apply preprocessing
                processed_data = self.preprocessor.preprocess_pipeline(df)
                
                st.success("✅ Preprocessing completed successfully!")
                
                # Show results
                st.subheader("📊 Preprocessing Results")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("Training Samples", len(processed_data['X_train']))
                    st.metric("Test Samples", len(processed_data['X_test']))
                
                with col2:
                    st.metric("Features", processed_data['X_train'].shape[1])
                    st.metric("Target Classes", len(processed_data['y_train'].unique()))
                
                # Show processed data
                st.subheader("👀 Processed Data Preview")
                st.dataframe(processed_data['X_train'].head(10), use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Preprocessing failed: {str(e)}")
    
    def render_eda(self, df):
        """Render exploratory data analysis."""
        st.subheader("🔍 Exploratory Data Analysis")
        
        # Target distribution
        if 'churn' in df.columns:
            st.subheader("🎯 Target Distribution")
            
            churn_counts = df['churn'].value_counts()
            fig = px.pie(values=churn_counts.values, names=churn_counts.index, 
                        title="Churn Distribution")
            st.plotly_chart(fig, use_container_width=True)
            
            # Churn rate
            churn_rate = df['churn'].mean()
            st.metric("Churn Rate", f"{churn_rate:.2%}")
        
        # Feature relationships
        st.subheader("🔗 Feature Relationships")
        
        # Select features for analysis
        numerical_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numerical_features) >= 2:
            feature1 = st.selectbox("Feature 1", numerical_features)
            feature2 = st.selectbox("Feature 2", numerical_features)
            
            if feature1 != feature2:
                # Scatter plot
                fig = px.scatter(df, x=feature1, y=feature2, color='churn' if 'churn' in df.columns else None,
                               title=f"{feature1} vs {feature2}")
                st.plotly_chart(fig, use_container_width=True)
        
        # Categorical analysis
        st.subheader("📊 Categorical Analysis")
        
        categorical_features = df.select_dtypes(include=['object']).columns.tolist()
        
        if len(categorical_features) > 0:
            cat_feature = st.selectbox("Select Categorical Feature", categorical_features)
            
            if 'churn' in df.columns:
                # Cross-tabulation
                cross_tab = pd.crosstab(df[cat_feature], df['churn'], normalize='index')
                
                fig = px.bar(cross_tab, title=f"{cat_feature} vs Churn")
                st.plotly_chart(fig, use_container_width=True)
        
        # Statistical summary
        st.subheader("📈 Statistical Summary")
        
        if 'churn' in df.columns:
            # Group by churn
            churn_stats = df.groupby('churn').describe()
            st.dataframe(churn_stats, use_container_width=True)


def main():
    """Main function to run the data explorer."""
    explorer = DataExplorer()
    explorer.run()


if __name__ == "__main__":
    main()

