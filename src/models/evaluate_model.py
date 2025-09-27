"""
Model evaluation module for customer churn prediction.

This module handles model evaluation, validation, and performance analysis.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from pathlib import Path
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
from sklearn.model_selection import learning_curve, validation_curve
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Handles model evaluation and performance analysis."""
    
    def __init__(self, output_dir: str = "evaluation_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_model(self, model_path: str) -> Any:
        """Load trained model."""
        logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)
        return model
    
    def load_data(self, X_path: str, y_path: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Load test data."""
        logger.info(f"Loading test data from {X_path} and {y_path}")
        X = pd.read_csv(X_path)
        y = pd.read_csv(y_path).squeeze()
        return X, y
    
    def evaluate_model_performance(self, model: Any, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Evaluate model performance metrics."""
        logger.info("Evaluating model performance...")
        
        # Make predictions
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1_score': f1_score(y, y_pred),
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y, y_pred_proba)
            metrics['precision_recall_auc'] = self._calculate_pr_auc(y, y_pred_proba)
        
        # Additional metrics
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        logger.info(f"Model performance evaluation completed")
        return metrics
    
    def _calculate_pr_auc(self, y_true: pd.Series, y_pred_proba: np.ndarray) -> float:
        """Calculate precision-recall AUC."""
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        return np.trapz(precision, recall)
    
    def create_confusion_matrix_plot(self, model: Any, X: pd.DataFrame, y: pd.Series, 
                                   model_name: str = "Model") -> None:
        """Create and save confusion matrix plot."""
        logger.info("Creating confusion matrix plot...")
        
        y_pred = model.predict(X)
        cm = confusion_matrix(y, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['No Churn', 'Churn'],
                   yticklabels=['No Churn', 'Churn'])
        plt.title(f'{model_name} - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Add metrics to plot
        accuracy = accuracy_score(y, y_pred)
        precision = precision_score(y, y_pred)
        recall = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        
        plt.figtext(0.02, 0.02, 
                   f'Accuracy: {accuracy:.3f}\nPrecision: {precision:.3f}\nRecall: {recall:.3f}\nF1-Score: {f1:.3f}',
                   fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{model_name.lower()}_confusion_matrix.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_roc_curve_plot(self, model: Any, X: pd.DataFrame, y: pd.Series, 
                            model_name: str = "Model") -> None:
        """Create and save ROC curve plot."""
        logger.info("Creating ROC curve plot...")
        
        if not hasattr(model, 'predict_proba'):
            logger.warning(f"{model_name} does not support probability prediction")
            return
        
        y_pred_proba = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, y_pred_proba)
        roc_auc = roc_auc_score(y, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{model_name} - ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{model_name.lower()}_roc_curve.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_precision_recall_curve_plot(self, model: Any, X: pd.DataFrame, y: pd.Series, 
                                        model_name: str = "Model") -> None:
        """Create and save precision-recall curve plot."""
        logger.info("Creating precision-recall curve plot...")
        
        if not hasattr(model, 'predict_proba'):
            logger.warning(f"{model_name} does not support probability prediction")
            return
        
        y_pred_proba = model.predict_proba(X)[:, 1]
        precision, recall, _ = precision_recall_curve(y, y_pred_proba)
        pr_auc = np.trapz(precision, recall)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='darkorange', lw=2, 
                label=f'PR curve (AUC = {pr_auc:.3f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'{model_name} - Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{model_name.lower()}_precision_recall_curve.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_feature_importance_plot(self, model: Any, feature_names: List[str], 
                                     model_name: str = "Model", top_n: int = 20) -> None:
        """Create and save feature importance plot."""
        logger.info("Creating feature importance plot...")
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            logger.warning(f"{model_name} does not support feature importance")
            return
        
        # Create feature importance DataFrame
        feature_importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        # Plot top N features
        plt.figure(figsize=(10, 8))
        top_features = feature_importance_df.head(top_n)
        sns.barplot(data=top_features, x='importance', y='feature')
        plt.title(f'{model_name} - Top {top_n} Feature Importance')
        plt.xlabel('Importance')
        plt.ylabel('Features')
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{model_name.lower()}_feature_importance.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_learning_curve_plot(self, model: Any, X: pd.DataFrame, y: pd.Series, 
                                 model_name: str = "Model") -> None:
        """Create and save learning curve plot."""
        logger.info("Creating learning curve plot...")
        
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y, cv=5, n_jobs=-1,
            train_sizes=np.linspace(0.1, 1.0, 10)
        )
        
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        val_mean = np.mean(val_scores, axis=1)
        val_std = np.std(val_scores, axis=1)
        
        plt.figure(figsize=(10, 6))
        plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training Score')
        plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                        alpha=0.1, color='blue')
        plt.plot(train_sizes, val_mean, 'o-', color='red', label='Validation Score')
        plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, 
                        alpha=0.1, color='red')
        plt.xlabel('Training Set Size')
        plt.ylabel('Score')
        plt.title(f'{model_name} - Learning Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'{model_name.lower()}_learning_curve.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_classification_report(self, model: Any, X: pd.DataFrame, y: pd.Series, 
                                     model_name: str = "Model") -> str:
        """Generate detailed classification report."""
        logger.info("Generating classification report...")
        
        y_pred = model.predict(X)
        report = classification_report(y, y_pred, target_names=['No Churn', 'Churn'])
        
        # Save report to file
        with open(self.output_dir / f'{model_name.lower()}_classification_report.txt', 'w') as f:
            f.write(f"Classification Report for {model_name}\n")
            f.write("=" * 50 + "\n\n")
            f.write(report)
        
        return report
    
    def evaluate_model_comprehensive(self, model: Any, X: pd.DataFrame, y: pd.Series, 
                                   feature_names: List[str], model_name: str = "Model") -> Dict:
        """Run comprehensive model evaluation."""
        logger.info(f"Starting comprehensive evaluation for {model_name}...")
        
        # Performance metrics
        metrics = self.evaluate_model_performance(model, X, y)
        
        # Create visualizations
        self.create_confusion_matrix_plot(model, X, y, model_name)
        self.create_roc_curve_plot(model, X, y, model_name)
        self.create_precision_recall_curve_plot(model, X, y, model_name)
        self.create_feature_importance_plot(model, feature_names, model_name)
        self.create_learning_curve_plot(model, X, y, model_name)
        
        # Generate classification report
        classification_report_text = self.generate_classification_report(model, X, y, model_name)
        
        # Compile results
        results = {
            'model_name': model_name,
            'metrics': metrics,
            'classification_report': classification_report_text,
            'evaluation_timestamp': pd.Timestamp.now().isoformat()
        }
        
        # Save results
        with open(self.output_dir / f'{model_name.lower()}_evaluation_results.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Comprehensive evaluation completed for {model_name}")
        return results
    
    def compare_models(self, model_results: Dict[str, Dict]) -> None:
        """Compare multiple models and create comparison plots."""
        logger.info("Creating model comparison...")
        
        # Extract metrics for comparison
        model_names = list(model_results.keys())
        metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        comparison_data = []
        for model_name, results in model_results.items():
            for metric in metrics_to_compare:
                if metric in results['metrics']:
                    comparison_data.append({
                        'Model': model_name,
                        'Metric': metric,
                        'Value': results['metrics'][metric]
                    })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Create comparison plot
        plt.figure(figsize=(12, 8))
        sns.barplot(data=comparison_df, x='Metric', y='Value', hue='Model')
        plt.title('Model Performance Comparison')
        plt.ylabel('Score')
        plt.xticks(rotation=45)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(self.output_dir / 'model_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
        
        # Create comparison table
        comparison_table = comparison_df.pivot(index='Model', columns='Metric', values='Value')
        comparison_table.to_csv(self.output_dir / 'model_comparison_table.csv')
        
        logger.info("Model comparison completed")


def main():
    """Main function to run model evaluation."""
    evaluator = ModelEvaluator()
    
    # Load test data
    X_test = pd.read_csv('data/processed/X_test_engineered.csv')
    y_test = pd.read_csv('data/processed/y_test_engineered.csv').squeeze()
    
    # Load feature names
    with open('data/processed/feature_metadata.pkl', 'rb') as f:
        import pickle
        metadata = pickle.load(f)
        feature_names = metadata['feature_names']
    
    # Load and evaluate best model
    best_model = evaluator.load_model('models/best_model.pkl')
    
    # Run comprehensive evaluation
    results = evaluator.evaluate_model_comprehensive(
        best_model, X_test, y_test, feature_names, "Best_Model"
    )
    
    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)
    for metric, value in results['metrics'].items():
        print(f"{metric}: {value:.4f}")
    
    print(f"\nEvaluation results saved to: {evaluator.output_dir}")


if __name__ == "__main__":
    main()

