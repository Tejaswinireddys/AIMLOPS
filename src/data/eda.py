"""
Exploratory Data Analysis module for customer churn prediction.

This module provides comprehensive EDA functionality including
statistical analysis, visualization, and data insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Tuple, Optional
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class EDAAnalyzer:
    """Handles exploratory data analysis for customer churn dataset."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.output_dir = self.data_dir / "eda_output"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_data(self, file_path: str) -> pd.DataFrame:
        """Load dataset for analysis."""
        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)
        logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
        return df
    
    def basic_info(self, df: pd.DataFrame) -> Dict:
        """Get basic information about the dataset."""
        logger.info("Generating basic dataset information...")
        
        info = {
            'shape': df.shape,
            'columns': list(df.columns),
            'data_types': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'duplicate_rows': df.duplicated().sum(),
            'memory_usage': df.memory_usage(deep=True).sum() / 1024**2,  # MB
        }
        
        # Numerical columns summary
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        info['numerical_summary'] = df[numerical_cols].describe().to_dict()
        
        # Categorical columns summary
        categorical_cols = df.select_dtypes(include=['object']).columns
        info['categorical_summary'] = {}
        for col in categorical_cols:
            info['categorical_summary'][col] = {
                'unique_values': df[col].nunique(),
                'most_frequent': df[col].mode().iloc[0] if not df[col].mode().empty else None,
                'frequency': df[col].value_counts().iloc[0] if not df[col].value_counts().empty else 0
            }
        
        return info
    
    def analyze_target_distribution(self, df: pd.DataFrame, target_col: str = 'churn') -> Dict:
        """Analyze target variable distribution."""
        logger.info(f"Analyzing target variable '{target_col}' distribution...")
        
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        
        target_analysis = {
            'count': df[target_col].value_counts().to_dict(),
            'percentage': df[target_col].value_counts(normalize=True).to_dict(),
            'class_imbalance_ratio': df[target_col].value_counts().min() / df[target_col].value_counts().max()
        }
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Count plot
        df[target_col].value_counts().plot(kind='bar', ax=ax1, color=['skyblue', 'salmon'])
        ax1.set_title(f'{target_col.title()} Distribution (Count)')
        ax1.set_xlabel(target_col)
        ax1.set_ylabel('Count')
        
        # Pie chart
        df[target_col].value_counts().plot(kind='pie', ax=ax2, autopct='%1.1f%%', 
                                          colors=['skyblue', 'salmon'])
        ax2.set_title(f'{target_col.title()} Distribution (Percentage)')
        ax2.set_ylabel('')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{target_col}_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return target_analysis
    
    def analyze_categorical_features(self, df: pd.DataFrame, target_col: str = 'churn') -> Dict:
        """Analyze categorical features and their relationship with target."""
        logger.info("Analyzing categorical features...")
        
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_analysis = {}
        
        # Create subplots for categorical features
        n_cols = 3
        n_rows = (len(categorical_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, col in enumerate(categorical_cols):
            if i >= len(axes):
                break
                
            # Cross-tabulation with target
            crosstab = pd.crosstab(df[col], df[target_col], normalize='index')
            
            # Plot
            crosstab.plot(kind='bar', ax=axes[i], stacked=True)
            axes[i].set_title(f'{col} vs {target_col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Proportion')
            axes[i].legend(title=target_col)
            axes[i].tick_params(axis='x', rotation=45)
            
            # Store analysis
            categorical_analysis[col] = {
                'churn_rate_by_category': crosstab[1].to_dict(),
                'category_counts': df[col].value_counts().to_dict()
            }
        
        # Hide empty subplots
        for i in range(len(categorical_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'categorical_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return categorical_analysis
    
    def analyze_numerical_features(self, df: pd.DataFrame, target_col: str = 'churn') -> Dict:
        """Analyze numerical features and their relationship with target."""
        logger.info("Analyzing numerical features...")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        numerical_analysis = {}
        
        # Create correlation matrix
        correlation_matrix = df[numerical_cols].corr()
        
        # Plot correlation heatmap
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f')
        plt.title('Correlation Matrix of Numerical Features')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Box plots for numerical features vs target
        n_cols = 3
        n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, col in enumerate(numerical_cols):
            if i >= len(axes):
                break
                
            # Box plot
            df.boxplot(column=col, by=target_col, ax=axes[i])
            axes[i].set_title(f'{col} by {target_col}')
            axes[i].set_xlabel(target_col)
            axes[i].set_ylabel(col)
        
        # Hide empty subplots
        for i in range(len(numerical_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'numerical_boxplots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Statistical analysis
        for col in numerical_cols:
            if col != target_col:
                group_stats = df.groupby(target_col)[col].agg(['mean', 'median', 'std']).to_dict()
                numerical_analysis[col] = group_stats
        
        return numerical_analysis
    
    def detect_outliers(self, df: pd.DataFrame) -> Dict:
        """Detect outliers in numerical columns."""
        logger.info("Detecting outliers...")
        
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        outlier_analysis = {}
        
        for col in numerical_cols:
            if col in ['customer_id']:  # Skip ID columns
                continue
                
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = (df[col] < lower_bound) | (df[col] > upper_bound)
            outlier_count = outliers.sum()
            outlier_percentage = (outlier_count / len(df)) * 100
            
            outlier_analysis[col] = {
                'outlier_count': outlier_count,
                'outlier_percentage': outlier_percentage,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
        
        return outlier_analysis
    
    def analyze_missing_values(self, df: pd.DataFrame) -> Dict:
        """Analyze missing values pattern."""
        logger.info("Analyzing missing values...")
        
        missing_analysis = {
            'missing_count': df.isnull().sum().to_dict(),
            'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
            'missing_pattern': df.isnull().sum(axis=1).value_counts().to_dict()
        }
        
        # Visualize missing values
        if df.isnull().sum().sum() > 0:
            plt.figure(figsize=(12, 8))
            sns.heatmap(df.isnull(), cbar=True, yticklabels=False)
            plt.title('Missing Values Pattern')
            plt.tight_layout()
            plt.savefig(self.output_dir / 'missing_values_pattern.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        return missing_analysis
    
    def generate_insights(self, df: pd.DataFrame, target_col: str = 'churn') -> List[str]:
        """Generate key insights from the analysis."""
        logger.info("Generating insights...")
        
        insights = []
        
        # Target distribution insights
        churn_rate = df[target_col].mean()
        insights.append(f"Overall churn rate: {churn_rate:.1%}")
        
        if churn_rate < 0.3:
            insights.append("Dataset has class imbalance - consider resampling techniques")
        
        # Categorical insights
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if col != target_col:
                churn_by_category = df.groupby(col)[target_col].mean()
                highest_churn = churn_by_category.idxmax()
                lowest_churn = churn_by_category.idxmin()
                
                insights.append(f"Highest churn rate in '{col}': {highest_churn} ({churn_by_category[highest_churn]:.1%})")
                insights.append(f"Lowest churn rate in '{col}': {lowest_churn} ({churn_by_category[lowest_churn]:.1%})")
        
        # Numerical insights
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if col != target_col:
                correlation = df[col].corr(df[target_col])
                if abs(correlation) > 0.3:
                    direction = "positive" if correlation > 0 else "negative"
                    insights.append(f"Strong {direction} correlation between '{col}' and churn: {correlation:.2f}")
        
        return insights
    
    def run_complete_eda(self, file_path: str, target_col: str = 'churn') -> Dict:
        """Run complete EDA analysis."""
        logger.info("Starting complete EDA analysis...")
        
        # Load data
        df = self.load_data(file_path)
        
        # Run all analyses
        results = {
            'basic_info': self.basic_info(df),
            'target_analysis': self.analyze_target_distribution(df, target_col),
            'categorical_analysis': self.analyze_categorical_features(df, target_col),
            'numerical_analysis': self.analyze_numerical_features(df, target_col),
            'outlier_analysis': self.detect_outliers(df),
            'missing_analysis': self.analyze_missing_values(df),
            'insights': self.generate_insights(df, target_col)
        }
        
        # Save results
        import json
        with open(self.output_dir / 'eda_results.json', 'w') as f:
            # Convert numpy types to Python types for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            json.dump(results, f, indent=2, default=convert_numpy)
        
        logger.info(f"EDA analysis completed. Results saved to {self.output_dir}")
        return results


def main():
    """Main function to run EDA."""
    analyzer = EDAAnalyzer()
    
    # Run complete EDA
    results = analyzer.run_complete_eda('data/raw/raw_customer_data.csv')
    
    # Print key insights
    print("\n" + "="*50)
    print("KEY INSIGHTS FROM EDA")
    print("="*50)
    for insight in results['insights']:
        print(f"• {insight}")
    
    print(f"\nEDA results saved to: {analyzer.output_dir}")


if __name__ == "__main__":
    main()

