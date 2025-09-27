"""
Data collection module for customer churn prediction.

This module handles data collection from various sources including
synthetic data generation, CSV files, and API endpoints.
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
from datetime import datetime, timedelta
import requests
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataCollector:
    """Handles data collection from multiple sources."""
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def generate_synthetic_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """
        Generate synthetic customer churn data for demonstration.
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with synthetic customer data
        """
        logger.info(f"Generating {n_samples} synthetic customer records...")
        
        np.random.seed(42)
        
        # Customer demographics
        data = {
            'customer_id': [f'CUST_{i:06d}' for i in range(n_samples)],
            'age': np.random.normal(45, 15, n_samples).astype(int),
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_samples),
            'marital_status': np.random.choice(['Single', 'Married', 'Divorced'], n_samples),
            'income': np.random.lognormal(10, 0.5, n_samples).astype(int),
        }
        
        # Customer service features
        data.update({
            'tenure_months': np.random.exponential(24, n_samples).astype(int),
            'contract_type': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
            'internet_service': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
            'phone_service': np.random.choice(['Yes', 'No'], n_samples),
            'multiple_lines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
            'online_security': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'online_backup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'device_protection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'tech_support': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'streaming_tv': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
            'streaming_movies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        })
        
        # Billing and payment features
        data.update({
            'monthly_charges': np.random.normal(65, 20, n_samples),
            'total_charges': np.random.normal(2300, 1000, n_samples),
            'payment_method': np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], n_samples),
            'paperless_billing': np.random.choice(['Yes', 'No'], n_samples),
        })
        
        # Usage patterns
        data.update({
            'calls_made': np.random.poisson(50, n_samples),
            'calls_duration': np.random.exponential(200, n_samples),
            'data_usage_gb': np.random.gamma(2, 10, n_samples),
            'support_tickets': np.random.poisson(2, n_samples),
            'last_interaction_days': np.random.exponential(30, n_samples).astype(int),
        })
        
        df = pd.DataFrame(data)
        
        # Generate churn based on business logic
        churn_probability = self._calculate_churn_probability(df)
        df['churn'] = np.random.binomial(1, churn_probability, n_samples)
        
        # Add timestamp
        df['created_at'] = datetime.now()
        
        logger.info(f"Generated {len(df)} records with {df['churn'].sum()} churned customers")
        return df
    
    def _calculate_churn_probability(self, df: pd.DataFrame) -> np.ndarray:
        """Calculate churn probability based on customer features."""
        prob = np.zeros(len(df))
        
        # Higher churn for month-to-month contracts
        prob += np.where(df['contract_type'] == 'Month-to-month', 0.3, 0)
        
        # Higher churn for electronic check payment
        prob += np.where(df['payment_method'] == 'Electronic check', 0.2, 0)
        
        # Higher churn for no internet service
        prob += np.where(df['internet_service'] == 'No', 0.1, 0)
        
        # Higher churn for high support tickets
        prob += np.where(df['support_tickets'] > 3, 0.3, 0)
        
        # Higher churn for low tenure
        prob += np.where(df['tenure_months'] < 12, 0.2, 0)
        
        # Higher churn for high monthly charges
        prob += np.where(df['monthly_charges'] > 80, 0.15, 0)
        
        # Base churn rate
        prob += 0.1
        
        return np.clip(prob, 0, 1)
    
    def collect_from_csv(self, file_path: str) -> pd.DataFrame:
        """
        Collect data from CSV file.
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            DataFrame with data from CSV
        """
        logger.info(f"Collecting data from {file_path}")
        
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        df = pd.read_csv(file_path)
        logger.info(f"Loaded {len(df)} records from CSV")
        return df
    
    def collect_from_api(self, api_url: str, params: Optional[Dict] = None) -> pd.DataFrame:
        """
        Collect data from API endpoint.
        
        Args:
            api_url: API endpoint URL
            params: Query parameters
            
        Returns:
            DataFrame with data from API
        """
        logger.info(f"Collecting data from API: {api_url}")
        
        try:
            response = requests.get(api_url, params=params)
            response.raise_for_status()
            
            data = response.json()
            df = pd.DataFrame(data)
            
            logger.info(f"Loaded {len(df)} records from API")
            return df
            
        except requests.RequestException as e:
            logger.error(f"Failed to collect data from API: {e}")
            raise
    
    def save_data(self, df: pd.DataFrame, filename: str) -> str:
        """
        Save DataFrame to file.
        
        Args:
            df: DataFrame to save
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        file_path = self.data_dir / filename
        
        if filename.endswith('.csv'):
            df.to_csv(file_path, index=False)
        elif filename.endswith('.parquet'):
            df.to_parquet(file_path, index=False)
        else:
            raise ValueError("Unsupported file format")
        
        logger.info(f"Saved data to {file_path}")
        return str(file_path)
    
    def collect_all_data(self) -> Dict[str, pd.DataFrame]:
        """
        Collect data from all sources.
        
        Returns:
            Dictionary with data from different sources
        """
        logger.info("Starting data collection from all sources...")
        
        data_sources = {}
        
        # Generate synthetic data
        synthetic_data = self.generate_synthetic_data(n_samples=10000)
        data_sources['synthetic'] = synthetic_data
        self.save_data(synthetic_data, 'synthetic_customer_data.csv')
        
        # You can add more data sources here
        # Example: Collect from external APIs, databases, etc.
        
        logger.info(f"Data collection completed. Collected from {len(data_sources)} sources")
        return data_sources


def main():
    """Main function to run data collection."""
    collector = DataCollector()
    
    # Collect all data
    all_data = collector.collect_all_data()
    
    # Combine all data sources
    combined_data = pd.concat(all_data.values(), ignore_index=True)
    
    # Save combined dataset
    output_path = collector.save_data(combined_data, 'raw_customer_data.csv')
    
    logger.info(f"Data collection completed. Combined dataset saved to: {output_path}")
    logger.info(f"Total records: {len(combined_data)}")
    logger.info(f"Churn rate: {combined_data['churn'].mean():.2%}")


if __name__ == "__main__":
    main()

