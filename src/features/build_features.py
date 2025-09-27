"""
Feature engineering module for customer churn prediction.

This module handles feature creation, transformation, and selection
for the customer churn dataset.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
import logging
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.decomposition import PCA
import yaml
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles feature engineering for customer churn prediction."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = self._load_config(config_path)
        self.feature_encoders = {}
        self.feature_scalers = {}
        self.feature_selectors = {}
        self.feature_names = []
        
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """Load feature engineering configuration."""
        default_config = {
            'numerical_features': [
                'age', 'income', 'tenure_months', 'monthly_charges',
                'total_charges', 'calls_made', 'calls_duration',
                'data_usage_gb', 'support_tickets', 'last_interaction_days'
            ],
            'categorical_features': [
                'gender', 'education', 'marital_status', 'contract_type',
                'internet_service', 'phone_service', 'multiple_lines',
                'online_security', 'online_backup', 'device_protection',
                'tech_support', 'streaming_tv', 'streaming_movies',
                'payment_method', 'paperless_billing'
            ],
            'target_feature': 'churn',
            'feature_selection': {
                'method': 'mutual_info',
                'k': 20,
                'threshold': 0.01
            },
            'scaling': {
                'method': 'standard',
                'fit_on_train': True
            },
            'encoding': {
                'categorical_method': 'onehot',
                'handle_unknown': 'ignore'
            }
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
                default_config.update(config)
        
        return default_config
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between important variables."""
        logger.info("Creating interaction features...")
        df_features = df.copy()
        
        # Age and tenure interaction
        if 'age' in df.columns and 'tenure_months' in df.columns:
            df_features['age_tenure_ratio'] = df['age'] / (df['tenure_months'] + 1)
        
        # Monthly charges and income interaction
        if 'monthly_charges' in df.columns and 'income' in df.columns:
            df_features['charges_income_ratio'] = df['monthly_charges'] / (df['income'] + 1)
        
        # Support tickets and tenure interaction
        if 'support_tickets' in df.columns and 'tenure_months' in df.columns:
            df_features['support_tickets_per_month'] = df['support_tickets'] / (df['tenure_months'] + 1)
        
        # Data usage and calls interaction
        if 'data_usage_gb' in df.columns and 'calls_made' in df.columns:
            df_features['data_per_call'] = df['data_usage_gb'] / (df['calls_made'] + 1)
        
        logger.info(f"Created {len(df_features.columns) - len(df.columns)} interaction features")
        return df_features
    
    def create_aggregation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create aggregation-based features."""
        logger.info("Creating aggregation features...")
        df_features = df.copy()
        
        # Customer lifetime value (simplified)
        if 'monthly_charges' in df.columns and 'tenure_months' in df.columns:
            df_features['customer_lifetime_value'] = df['monthly_charges'] * df['tenure_months']
        
        # Usage intensity
        if 'calls_made' in df.columns and 'data_usage_gb' in df.columns:
            df_features['usage_intensity'] = (df['calls_made'] + df['data_usage_gb']) / 2
        
        # Service complexity (count of services)
        service_columns = [
            'phone_service', 'online_security', 'online_backup', 'device_protection',
            'tech_support', 'streaming_tv', 'streaming_movies'
        ]
        available_service_columns = [col for col in service_columns if col in df.columns]
        
        if available_service_columns:
            df_features['service_count'] = df[available_service_columns].apply(
                lambda x: sum(1 for val in x if val in ['Yes', 'yes', 1, True]), axis=1
            )
        
        # Risk score based on multiple factors
        risk_factors = []
        if 'contract_type' in df.columns:
            risk_factors.append(df['contract_type'].isin(['Month-to-month']).astype(int))
        if 'payment_method' in df.columns:
            risk_factors.append(df['payment_method'].isin(['Electronic check']).astype(int))
        if 'support_tickets' in df.columns:
            risk_factors.append((df['support_tickets'] > 3).astype(int))
        
        if risk_factors:
            df_features['risk_score'] = sum(risk_factors)
        
        logger.info(f"Created {len(df_features.columns) - len(df.columns)} aggregation features")
        return df_features
    
    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create temporal and time-based features."""
        logger.info("Creating temporal features...")
        df_features = df.copy()
        
        # Tenure categories
        if 'tenure_months' in df.columns:
            df_features['tenure_category'] = pd.cut(
                df['tenure_months'],
                bins=[0, 12, 24, 36, float('inf')],
                labels=['New', 'Established', 'Loyal', 'Veteran']
            )
        
        # Age categories
        if 'age' in df.columns:
            df_features['age_category'] = pd.cut(
                df['age'],
                bins=[0, 30, 45, 60, float('inf')],
                labels=['Young', 'Middle', 'Senior', 'Elderly']
            )
        
        # Income categories
        if 'income' in df.columns:
            df_features['income_category'] = pd.cut(
                df['income'],
                bins=[0, 30000, 60000, 100000, float('inf')],
                labels=['Low', 'Medium', 'High', 'Very High']
            )
        
        # Monthly charges categories
        if 'monthly_charges' in df.columns:
            df_features['charges_category'] = pd.cut(
                df['monthly_charges'],
                bins=[0, 50, 80, 120, float('inf')],
                labels=['Low', 'Medium', 'High', 'Very High']
            )
        
        logger.info(f"Created {len(df_features.columns) - len(df.columns)} temporal features")
        return df_features
    
    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create statistical features."""
        logger.info("Creating statistical features...")
        df_features = df.copy()
        
        # Z-scores for numerical features
        numerical_cols = [col for col in self.config['numerical_features'] if col in df.columns]
        
        for col in numerical_cols:
            if col != 'churn':
                mean_val = df[col].mean()
                std_val = df[col].std()
                if std_val > 0:
                    df_features[f'{col}_zscore'] = (df[col] - mean_val) / std_val
        
        # Percentile ranks
        for col in numerical_cols:
            if col != 'churn':
                df_features[f'{col}_percentile'] = df[col].rank(pct=True)
        
        logger.info(f"Created {len(df_features.columns) - len(df.columns)} statistical features")
        return df_features
    
    def encode_categorical_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Encode categorical features."""
        logger.info("Encoding categorical features...")
        df_encoded = df.copy()
        
        categorical_cols = [col for col in self.config['categorical_features'] if col in df.columns]
        
        if self.config['encoding']['categorical_method'] == 'onehot':
            for col in categorical_cols:
                if col in df_encoded.columns:
                    if fit:
                        encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
                        encoded_features = encoder.fit_transform(df_encoded[[col]])
                        self.feature_encoders[col] = encoder
                    else:
                        if col in self.feature_encoders:
                            encoder = self.feature_encoders[col]
                            encoded_features = encoder.transform(df_encoded[[col]])
                        else:
                            continue
                    
                    # Create column names
                    feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0]]
                    
                    # Add encoded features to dataframe
                    encoded_df = pd.DataFrame(encoded_features, columns=feature_names, index=df_encoded.index)
                    df_encoded = pd.concat([df_encoded, encoded_df], axis=1)
                    
                    # Remove original categorical column
                    df_encoded = df_encoded.drop(columns=[col])
        
        elif self.config['encoding']['categorical_method'] == 'label':
            for col in categorical_cols:
                if col in df_encoded.columns:
                    if fit:
                        encoder = LabelEncoder()
                        df_encoded[col] = encoder.fit_transform(df_encoded[col].astype(str))
                        self.feature_encoders[col] = encoder
                    else:
                        if col in self.feature_encoders:
                            encoder = self.feature_encoders[col]
                            # Handle unseen categories
                            unique_values = df_encoded[col].unique()
                            known_values = encoder.classes_
                            for value in unique_values:
                                if value not in known_values:
                                    df_encoded[col] = df_encoded[col].replace(value, known_values[0])
                            df_encoded[col] = encoder.transform(df_encoded[col].astype(str))
        
        logger.info(f"Encoded {len(categorical_cols)} categorical features")
        return df_encoded
    
    def scale_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Scale numerical features."""
        logger.info("Scaling features...")
        df_scaled = df.copy()
        
        # Get numerical columns (excluding target)
        numerical_cols = [col for col in df.columns if col not in ['churn', 'customer_id']]
        numerical_cols = [col for col in numerical_cols if df[col].dtype in ['int64', 'float64']]
        
        if numerical_cols:
            if fit:
                if self.config['scaling']['method'] == 'standard':
                    scaler = StandardScaler()
                else:
                    scaler = StandardScaler()  # Default to standard scaler
                
                df_scaled[numerical_cols] = scaler.fit_transform(df_scaled[numerical_cols])
                self.feature_scalers['numerical'] = scaler
            else:
                if 'numerical' in self.feature_scalers:
                    scaler = self.feature_scalers['numerical']
                    df_scaled[numerical_cols] = scaler.transform(df_scaled[numerical_cols])
        
        logger.info(f"Scaled {len(numerical_cols)} numerical features")
        return df_scaled
    
    def select_features(self, X: pd.DataFrame, y: pd.Series, fit: bool = True) -> pd.DataFrame:
        """Select most important features."""
        logger.info("Selecting features...")
        
        if fit:
            if self.config['feature_selection']['method'] == 'mutual_info':
                selector = SelectKBest(
                    score_func=mutual_info_classif,
                    k=min(self.config['feature_selection']['k'], X.shape[1])
                )
            elif self.config['feature_selection']['method'] == 'f_classif':
                selector = SelectKBest(
                    score_func=f_classif,
                    k=min(self.config['feature_selection']['k'], X.shape[1])
                )
            else:
                selector = SelectKBest(
                    score_func=mutual_info_classif,
                    k=min(self.config['feature_selection']['k'], X.shape[1])
                )
            
            X_selected = selector.fit_transform(X, y)
            self.feature_selectors['main'] = selector
            self.feature_names = X.columns[selector.get_support()].tolist()
        else:
            if 'main' in self.feature_selectors:
                selector = self.feature_selectors['main']
                X_selected = selector.transform(X)
            else:
                X_selected = X
                self.feature_names = list(X.columns)
        
        # Create DataFrame with selected features
        if fit:
            X_selected_df = pd.DataFrame(X_selected, columns=self.feature_names, index=X.index)
        else:
            X_selected_df = pd.DataFrame(X_selected, columns=self.feature_names, index=X.index)
        
        logger.info(f"Selected {len(self.feature_names)} features out of {X.shape[1]}")
        return X_selected_df
    
    def apply_pca(self, X: pd.DataFrame, n_components: Optional[int] = None, fit: bool = True) -> pd.DataFrame:
        """Apply PCA for dimensionality reduction."""
        logger.info("Applying PCA...")
        
        if n_components is None:
            n_components = min(20, X.shape[1])
        
        if fit:
            pca = PCA(n_components=n_components)
            X_pca = pca.fit_transform(X)
            self.feature_selectors['pca'] = pca
        else:
            if 'pca' in self.feature_selectors:
                pca = self.feature_selectors['pca']
                X_pca = pca.transform(X)
            else:
                X_pca = X
        
        # Create column names for PCA features
        pca_columns = [f'pca_{i}' for i in range(X_pca.shape[1])]
        X_pca_df = pd.DataFrame(X_pca, columns=pca_columns, index=X.index)
        
        logger.info(f"Applied PCA: {X.shape[1]} -> {X_pca.shape[1]} components")
        return X_pca_df
    
    def build_feature_pipeline(self, df: pd.DataFrame, target_col: str = 'churn', fit: bool = True) -> Dict:
        """Run complete feature engineering pipeline."""
        logger.info("Starting feature engineering pipeline...")
        
        # Create all feature types
        df_features = df.copy()
        
        # Interaction features
        df_features = self.create_interaction_features(df_features)
        
        # Aggregation features
        df_features = self.create_aggregation_features(df_features)
        
        # Temporal features
        df_features = self.create_temporal_features(df_features)
        
        # Statistical features
        df_features = self.create_statistical_features(df_features)
        
        # Encode categorical features
        df_features = self.encode_categorical_features(df_features, fit=fit)
        
        # Scale features
        df_features = self.scale_features(df_features, fit=fit)
)
        
        # Separate features and target
        if target_col in df_features.columns:
            X = df_features.drop(columns=[target_col])
            y = df_features[target_col]
        else:
            X = df_features
            y = None
        
        # Feature selection
        if y is not None and fit:
            X_selected = self.select_features(X, y, fit=fit)
        else:
            X_selected = X
        
        # Apply PCA (optional)
        if self.config.get('apply_pca', False):
            X_final = self.apply_pca(X_selected, fit=fit)
        else:
            X_final = X_selected
        
        result = {
            'X': X_final,
            'y': y,
            'feature_names': self.feature_names,
            'feature_encoders': self.feature_encoders,
            'feature_scalers': self.feature_scalers,
            'feature_selectors': self.feature_selectors,
            'original_shape': df.shape,
            'final_shape': X_final.shape
        }
        
        logger.info(f"Feature engineering completed. Shape: {df.shape} -> {X_final.shape}")
        return result
    
    def save_features(self, features: Dict, output_dir: str = "data/processed"):
        """Save engineered features and metadata."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save features
        features['X'].to_csv(output_path / 'engineered_features.csv', index=False)
        if features['y'] is not None:
            features['y'].to_csv(output_path / 'target.csv', index=False)
        
        # Save metadata
        metadata = {
            'feature_names': features['feature_names'],
            'original_shape': features['original_shape'],
            'final_shape': features['final_shape'],
            'feature_encoders': features['feature_encoders'],
            'feature_scalers': features['feature_scalers'],
            'feature_selectors': features['feature_selectors']
        }
        
        with open(output_path / 'feature_metadata.pkl', 'wb') as f:
            pickle.dump(metadata, f)
        
        # Save feature importance scores
        if 'main' in features['feature_selectors']:
            selector = features['feature_selectors']['main']
            feature_scores = pd.DataFrame({
                'feature': features['feature_names'],
                'score': selector.scores_[selector.get_support()]
            }).sort_values('score', ascending=False)
            
            feature_scores.to_csv(output_path / 'feature_importance.csv', index=False)
        
        logger.info(f"Features saved to {output_path}")


def main():
    """Main function to run feature engineering."""
    # Load preprocessed data
    X_train = pd.read_csv('data/processed/X_train.csv')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').squeeze()
    y_test = pd.read_csv('data/processed/y_test.csv').squeeze()
    
    # Initialize feature engineer
    feature_engineer = FeatureEngineer()
    
    # Build features for training data
    train_features = feature_engineer.build_feature_pipeline(
        pd.concat([X_train, y_train], axis=1), 
        target_col='churn', 
        fit=True
    )
    
    # Build features for test data
    test_features = feature_engineer.build_feature_pipeline(
        pd.concat([X_test, y_test], axis=1), 
        target_col='churn', 
        fit=False
    )
    
    # Save features
    feature_engineer.save_features(train_features)
    
    # Save test features
    test_features['X'].to_csv('data/processed/X_test_engineered.csv', index=False)
    test_features['y'].to_csv('data/processed/y_test_engineered.csv', index=False)
    
    logger.info("Feature engineering completed successfully")


if __name__ == "__main__":
    main()

