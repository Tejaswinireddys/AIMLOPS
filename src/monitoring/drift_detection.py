"""
Data drift detection for the customer churn prediction system.

This module provides data drift detection using statistical tests
and distribution comparisons to monitor model performance degradation.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from datetime import datetime, timedelta
from scipy import stats
from scipy.stats import ks_2samp, chi2_contingency
from sklearn.metrics import mutual_info_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DriftDetector:
    """Detects data drift in input features and model performance."""
    
    def __init__(self, reference_data: pd.DataFrame, drift_threshold: float = 0.05):
        self.reference_data = reference_data
        self.drift_threshold = drift_threshold
        self.drift_results = {}
        
    def detect_numerical_drift(self, current_data: pd.DataFrame, feature: str) -> Dict[str, Any]:
        """Detect drift in numerical features using Kolmogorov-Smirnov test."""
        try:
            if feature not in self.reference_data.columns or feature not in current_data.columns:
                return {'drift_detected': False, 'error': 'Feature not found'}
            
            ref_values = self.reference_data[feature].dropna()
            current_values = current_data[feature].dropna()
            
            if len(ref_values) == 0 or len(current_values) == 0:
                return {'drift_detected': False, 'error': 'No data available'}
            
            # Kolmogorov-Smirnov test
            ks_statistic, ks_p_value = ks_2samp(ref_values, current_values)
            
            # Calculate distribution statistics
            ref_mean = ref_values.mean()
            ref_std = ref_values.std()
            current_mean = current_values.mean()
            current_std = current_values.std()
            
            # Calculate drift metrics
            mean_drift = abs(current_mean - ref_mean) / ref_std if ref_std > 0 else 0
            std_drift = abs(current_std - ref_std) / ref_std if ref_std > 0 else 0
            
            drift_detected = ks_p_value < self.drift_threshold
            
            result = {
                'drift_detected': drift_detected,
                'ks_statistic': ks_statistic,
                'ks_p_value': ks_p_value,
                'mean_drift': mean_drift,
                'std_drift': std_drift,
                'ref_mean': ref_mean,
                'ref_std': ref_std,
                'current_mean': current_mean,
                'current_std': current_std,
                'ref_count': len(ref_values),
                'current_count': len(current_values)
            }
            
            logger.info(f"Numerical drift detection for {feature}: drift={drift_detected}, p_value={ks_p_value:.4f}")
            return result
            
        except Exception as e:
            logger.error(f"Error detecting numerical drift for {feature}: {e}")
            return {'drift_detected': False, 'error': str(e)}
    
    def detect_categorical_drift(self, current_data: pd.DataFrame, feature: str) -> Dict[str, Any]:
        """Detect drift in categorical features using chi-square test."""
        try:
            if feature not in self.reference_data.columns or feature not in current_data.columns:
                return {'drift_detected': False, 'error': 'Feature not found'}
            
            ref_values = self.reference_data[feature].dropna()
            current_values = current_data[feature].dropna()
            
            if len(ref_values) == 0 or len(current_values) == 0:
                return {'drift_detected': False, 'error': 'No data available'}
            
            # Get unique values from both datasets
            all_values = set(ref_values.unique()) | set(current_values.unique())
            
            # Create contingency table
            ref_counts = ref_values.value_counts()
            current_counts = current_values.value_counts()
            
            # Ensure all categories are represented
            ref_counts = ref_counts.reindex(all_values, fill_value=0)
            current_counts = current_counts.reindex(all_values, fill_value=0)
            
            # Chi-square test
            contingency_table = np.array([ref_counts.values, current_counts.values])
            chi2_statistic, chi2_p_value, dof, expected = chi2_contingency(contingency_table)
            
            # Calculate distribution differences
            ref_proportions = ref_counts / ref_counts.sum()
            current_proportions = current_counts / current_counts.sum()
            
            # Calculate KL divergence
            kl_divergence = self._calculate_kl_divergence(ref_proportions, current_proportions)
            
            drift_detected = chi2_p_value < self.drift_threshold
            
            result = {
                'drift_detected': drift_detected,
                'chi2_statistic': chi2_statistic,
                'chi2_p_value': chi2_p_value,
                'kl_divergence': kl_divergence,
                'ref_proportions': ref_proportions.to_dict(),
                'current_proportions': current_proportions.to_dict(),
                'ref_count': len(ref_values),
                'current_count': len(current_values)
            }
            
            logger.info(f"Categorical drift detection for {feature}: drift={drift_detected}, p_value={chi2_p_value:.4f}")
            return result
            
        except Exception as e:
            logger.error(f"Error detecting categorical drift for {feature}: {e}")
            return {'drift_detected': False, 'error': str(e)}
    
    def _calculate_kl_divergence(self, p: pd.Series, q: pd.Series) -> float:
        """Calculate KL divergence between two distributions."""
        try:
            # Add small epsilon to avoid log(0)
            epsilon = 1e-10
            p_smooth = p + epsilon
            q_smooth = q + epsilon
            
            # Normalize
            p_smooth = p_smooth / p_smooth.sum()
            q_smooth = q_smooth / q_smooth.sum()
            
            # Calculate KL divergence
            kl_div = np.sum(p_smooth * np.log(p_smooth / q_smooth))
            return kl_div
        except:
            return 0.0
    
    def detect_concept_drift(self, current_data: pd.DataFrame, target_feature: str) -> Dict[str, Any]:
        """Detect concept drift by comparing target variable distributions."""
        try:
            if target_feature not in self.reference_data.columns or target_feature not in current_data.columns:
                return {'drift_detected': False, 'error': 'Target feature not found'}
            
            ref_target = self.reference_data[target_feature].dropna()
            current_target = current_data[target_feature].dropna()
            
            if len(ref_target) == 0 or len(current_target) == 0:
                return {'drift_detected': False, 'error': 'No target data available'}
            
            # Calculate target distribution
            ref_distribution = ref_target.value_counts(normalize=True)
            current_distribution = current_target.value_counts(normalize=True)
            
            # Chi-square test for target distribution
            all_categories = set(ref_distribution.index) | set(current_distribution.index)
            ref_counts = ref_distribution.reindex(all_categories, fill_value=0) * len(ref_target)
            current_counts = current_distribution.reindex(all_categories, fill_value=0) * len(current_target)
            
            contingency_table = np.array([ref_counts.values, current_counts.values])
            chi2_statistic, chi2_p_value, dof, expected = chi2_contingency(contingency_table)
            
            # Calculate distribution shift
            distribution_shift = abs(current_distribution.get(1, 0) - ref_distribution.get(1, 0))
            
            drift_detected = chi2_p_value < self.drift_threshold
            
            result = {
                'drift_detected': drift_detected,
                'chi2_statistic': chi2_statistic,
                'chi2_p_value': chi2_p_value,
                'distribution_shift': distribution_shift,
                'ref_distribution': ref_distribution.to_dict(),
                'current_distribution': current_distribution.to_dict(),
                'ref_count': len(ref_target),
                'current_count': len(current_target)
            }
            
            logger.info(f"Concept drift detection: drift={drift_detected}, p_value={chi2_p_value:.4f}")
            return result
            
        except Exception as e:
            logger.error(f"Error detecting concept drift: {e}")
            return {'drift_detected': False, 'error': str(e)}
    
    def detect_feature_drift(self, current_data: pd.DataFrame, features: List[str]) -> Dict[str, Any]:
        """Detect drift across multiple features."""
        drift_results = {}
        drifted_features = []
        
        for feature in features:
            if feature in current_data.columns:
                if current_data[feature].dtype in ['int64', 'float64']:
                    result = self.detect_numerical_drift(current_data, feature)
                else:
                    result = self.detect_categorical_drift(current_data, feature)
                
                drift_results[feature] = result
                
                if result.get('drift_detected', False):
                    drifted_features.append(feature)
        
        overall_drift = len(drifted_features) > 0
        
        return {
            'overall_drift': overall_drift,
            'drifted_features': drifted_features,
            'drift_count': len(drifted_features),
            'total_features': len(features),
            'drift_percentage': len(drifted_features) / len(features) * 100,
            'feature_results': drift_results
        }
    
    def create_drift_report(self, current_data: pd.DataFrame, features: List[str], 
                          target_feature: str = 'churn') -> Dict[str, Any]:
        """Create comprehensive drift report."""
        logger.info("Creating drift report...")
        
        # Feature drift detection
        feature_drift = self.detect_feature_drift(current_data, features)
        
        # Concept drift detection
        concept_drift = self.detect_concept_drift(current_data, target_feature)
        
        # Overall drift assessment
        overall_drift = feature_drift['overall_drift'] or concept_drift.get('drift_detected', False)
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'overall_drift': overall_drift,
            'feature_drift': feature_drift,
            'concept_drift': concept_drift,
            'drift_summary': {
                'total_features': len(features),
                'drifted_features': len(feature_drift['drifted_features']),
                'drift_percentage': feature_drift['drift_percentage'],
                'concept_drift_detected': concept_drift.get('drift_detected', False)
            }
        }
        
        # Save report
        self._save_drift_report(report)
        
        logger.info(f"Drift report created: overall_drift={overall_drift}")
        return report
    
    def _save_drift_report(self, report: Dict[str, Any]):
        """Save drift report to file."""
        try:
            output_dir = Path("monitoring/drift_reports")
            output_dir.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_file = output_dir / f"drift_report_{timestamp}.json"
            
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            logger.info(f"Drift report saved to {report_file}")
            
        except Exception as e:
            logger.error(f"Failed to save drift report: {e}")
    
    def create_drift_visualizations(self, current_data: pd.DataFrame, features: List[str]):
        """Create visualizations for drift detection."""
        try:
            output_dir = Path("monitoring/drift_plots")
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Create subplots
            n_features = len(features)
            n_cols = 3
            n_rows = (n_features + n_cols - 1) // n_cols
            
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
            if n_rows == 1:
                axes = [axes] if n_cols == 1 else axes
            else:
                axes = axes.flatten()
            
            for i, feature in enumerate(features):
                if i >= len(axes):
                    break
                
                if feature in current_data.columns and feature in self.reference_data.columns:
                    if current_data[feature].dtype in ['int64', 'float64']:
                        # Numerical feature
                        ref_values = self.reference_data[feature].dropna()
                        current_values = current_data[feature].dropna()
                        
                        axes[i].hist(ref_values, alpha=0.5, label='Reference', bins=30)
                        axes[i].hist(current_values, alpha=0.5, label='Current', bins=30)
                        axes[i].set_title(f'{feature} Distribution')
                        axes[i].legend()
                    else:
                        # Categorical feature
                        ref_counts = self.reference_data[feature].value_counts(normalize=True)
                        current_counts = current_data[feature].value_counts(normalize=True)
                        
                        x = np.arange(len(ref_counts))
                        width = 0.35
                        
                        axes[i].bar(x - width/2, ref_counts.values, width, label='Reference')
                        axes[i].bar(x + width/2, current_counts.values, width, label='Current')
                        axes[i].set_title(f'{feature} Distribution')
                        axes[i].set_xticks(x)
                        axes[i].set_xticklabels(ref_counts.index, rotation=45)
                        axes[i].legend()
            
            # Hide empty subplots
            for i in range(len(features), len(axes)):
                axes[i].set_visible(False)
            
            plt.tight_layout()
            plt.savefig(output_dir / 'drift_visualizations.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            logger.info(f"Drift visualizations saved to {output_dir}")
            
        except Exception as e:
            logger.error(f"Failed to create drift visualizations: {e}")


class ModelPerformanceMonitor:
    """Monitors model performance degradation."""
    
    def __init__(self, reference_metrics: Dict[str, float]):
        self.reference_metrics = reference_metrics
        self.performance_threshold = 0.05  # 5% degradation threshold
    
    def detect_performance_drift(self, current_metrics: Dict[str, float]) -> Dict[str, Any]:
        """Detect model performance drift."""
        drift_results = {}
        
        for metric_name, current_value in current_metrics.items():
            if metric_name in self.reference_metrics:
                reference_value = self.reference_metrics[metric_name]
                
                # Calculate performance degradation
                degradation = (reference_value - current_value) / reference_value
                
                drift_detected = degradation > self.performance_threshold
                
                drift_results[metric_name] = {
                    'drift_detected': drift_detected,
                    'reference_value': reference_value,
                    'current_value': current_value,
                    'degradation': degradation,
                    'degradation_percentage': degradation * 100
                }
        
        overall_drift = any(result['drift_detected'] for result in drift_results.values())
        
        return {
            'overall_drift': overall_drift,
            'drift_results': drift_results,
            'drifted_metrics': [name for name, result in drift_results.items() if result['drift_detected']]
        }
    
    def get_performance_summary(self, current_metrics: Dict[str, float]) -> Dict[str, Any]:
        """Get performance summary with drift detection."""
        drift_detection = self.detect_performance_drift(current_metrics)
        
        return {
            'timestamp': datetime.now().isoformat(),
            'current_metrics': current_metrics,
            'reference_metrics': self.reference_metrics,
            'drift_detection': drift_detection,
            'performance_summary': {
                'overall_drift': drift_detection['overall_drift'],
                'drifted_metrics_count': len(drift_detection['drifted_metrics']),
                'total_metrics': len(current_metrics)
            }
        }

