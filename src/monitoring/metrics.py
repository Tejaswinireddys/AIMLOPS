"""
Metrics collection and monitoring for the customer churn prediction system.

This module provides metrics collection, monitoring, and alerting
for model performance, API performance, and system health.
"""

import time
import psutil
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from dataclasses import dataclass
from prometheus_client import Counter, Histogram, Gauge, start_http_server, CollectorRegistry
import pandas as pd
import numpy as np
from pathlib import Path
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelMetrics:
    """Model performance metrics."""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    prediction_count: int
    error_count: int
    avg_response_time: float


@dataclass
class SystemMetrics:
    """System performance metrics."""
    cpu_usage: float
    memory_usage: float
    disk_usage: float
    network_io: Dict[str, float]
    uptime: float


class MetricsCollector:
    """Collects and stores metrics for the application."""
    
    def __init__(self, metrics_file: str = "metrics/metrics.json"):
        self.metrics_file = Path(metrics_file)
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize Prometheus metrics
        self.registry = CollectorRegistry()
        self._setup_prometheus_metrics()
        
        # Metrics storage
        self.metrics_history = []
        self.model_metrics = {}
        self.system_metrics = {}
        
    def _setup_prometheus_metrics(self):
        """Setup Prometheus metrics."""
        # API metrics
        self.request_count = Counter(
            'api_requests_total',
            'Total number of API requests',
            ['method', 'endpoint', 'status_code'],
            registry=self.registry
        )
        
        self.request_duration = Histogram(
            'api_request_duration_seconds',
            'API request duration in seconds',
            ['method', 'endpoint'],
            registry=self.registry
        )
        
        # Model metrics
        self.predictions_total = Counter(
            'model_predictions_total',
            'Total number of model predictions',
            ['model_name', 'prediction'],
            registry=self.registry
        )
        
        self.prediction_duration = Histogram(
            'model_prediction_duration_seconds',
            'Model prediction duration in seconds',
            ['model_name'],
            registry=self.registry
        )
        
        self.model_accuracy = Gauge(
            'model_accuracy',
            'Model accuracy',
            ['model_name'],
            registry=self.registry
        )
        
        # System metrics
        self.cpu_usage = Gauge(
            'system_cpu_usage_percent',
            'CPU usage percentage',
            registry=self.registry
        )
        
        self.memory_usage = Gauge(
            'system_memory_usage_percent',
            'Memory usage percentage',
            registry=self.registry
        )
        
        self.disk_usage = Gauge(
            'system_disk_usage_percent',
            'Disk usage percentage',
            registry=self.registry
        )
    
    def record_api_request(self, method: str, endpoint: str, status_code: int, duration: float):
        """Record API request metrics."""
        self.request_count.labels(method=method, endpoint=endpoint, status_code=status_code).inc()
        self.request_duration.labels(method=method, endpoint=endpoint).observe(duration)
        
        logger.info(f"API request recorded: {method} {endpoint} {status_code} {duration:.3f}s")
    
    def record_model_prediction(self, model_name: str, prediction: bool, duration: float):
        """Record model prediction metrics."""
        self.predictions_total.labels(model_name=model_name, prediction=str(prediction)).inc()
        self.prediction_duration.labels(model_name=model_name).observe(duration)
        
        logger.info(f"Model prediction recorded: {model_name} {prediction} {duration:.3f}s")
    
    def update_model_accuracy(self, model_name: str, accuracy: float):
        """Update model accuracy metric."""
        self.model_accuracy.labels(model_name=model_name).set(accuracy)
        
        logger.info(f"Model accuracy updated: {model_name} {accuracy:.3f}")
    
    def collect_system_metrics(self) -> SystemMetrics:
        """Collect system performance metrics."""
        try:
            # CPU usage
            cpu_usage = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_usage = memory.percent
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_usage = (disk.used / disk.total) * 100
            
            # Network I/O
            network = psutil.net_io_counters()
            network_io = {
                'bytes_sent': network.bytes_sent,
                'bytes_recv': network.bytes_recv,
                'packets_sent': network.packets_sent,
                'packets_recv': network.packets_recv
            }
            
            # Uptime
            uptime = time.time() - psutil.boot_time()
            
            metrics = SystemMetrics(
                cpu_usage=cpu_usage,
                memory_usage=memory_usage,
                disk_usage=disk_usage,
                network_io=network_io,
                uptime=uptime
            )
            
            # Update Prometheus metrics
            self.cpu_usage.set(cpu_usage)
            self.memory_usage.set(memory_usage)
            self.disk_usage.set(disk_usage)
            
            self.system_metrics = metrics
            return metrics
            
        except Exception as e:
            logger.error(f"Failed to collect system metrics: {e}")
            return None
    
    def collect_model_metrics(self, model_name: str, predictions: List[bool], 
                            actuals: List[bool], response_times: List[float]) -> ModelMetrics:
        """Collect model performance metrics."""
        try:
            # Calculate metrics
            accuracy = np.mean([p == a for p, a in zip(predictions, actuals)])
            precision = self._calculate_precision(predictions, actuals)
            recall = self._calculate_recall(predictions, actuals)
            f1_score = self._calculate_f1_score(precision, recall)
            roc_auc = self._calculate_roc_auc(predictions, actuals)
            
            # Count predictions and errors
            prediction_count = len(predictions)
            error_count = sum(1 for p, a in zip(predictions, actuals) if p != a)
            
            # Average response time
            avg_response_time = np.mean(response_times) if response_times else 0.0
            
            metrics = ModelMetrics(
                accuracy=accuracy,
                precision=precision,
                recall=recall,
                f1_score=f1_score,
                roc_auc=roc_auc,
                prediction_count=prediction_count,
                error_count=error_count,
                avg_response_time=avg_response_time
            )
            
            # Update Prometheus metrics
            self.update_model_accuracy(model_name, accuracy)
            
            self.model_metrics[model_name] = metrics
            return metrics
            
        except Exception as e:
            logger.error(f"Failed to collect model metrics: {model_name}: {e}")
            return None
    
    def _calculate_precision(self, predictions: List[bool], actuals: List[bool]) -> float:
        """Calculate precision score."""
        true_positives = sum(1 for p, a in zip(predictions, actuals) if p and a)
        false_positives = sum(1 for p, a in zip(predictions, actuals) if p and not a)
        return true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    
    def _calculate_recall(self, predictions: List[bool], actuals: List[bool]) -> float:
        """Calculate recall score."""
        true_positives = sum(1 for p, a in zip(predictions, actuals) if p and a)
        false_negatives = sum(1 for p, a in zip(predictions, actuals) if not p and a)
        return true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    
    def _calculate_f1_score(self, precision: float, recall: float) -> float:
        """Calculate F1 score."""
        return 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    def _calculate_roc_auc(self, predictions: List[bool], actuals: List[bool]) -> float:
        """Calculate ROC AUC score."""
        try:
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(actuals, predictions)
        except:
            return 0.0
    
    def save_metrics(self):
        """Save metrics to file."""
        try:
            metrics_data = {
                'timestamp': datetime.now().isoformat(),
                'model_metrics': {name: self._metrics_to_dict(metrics) for name, metrics in self.model_metrics.items()},
                'system_metrics': self._system_metrics_to_dict(self.system_metrics),
                'metrics_history': self.metrics_history[-100:]  # Keep last 100 entries
            }
            
            with open(self.metrics_file, 'w') as f:
                json.dump(metrics_data, f, indent=2, default=str)
            
            logger.info(f"Metrics saved to {self.metrics_file}")
            
        except Exception as e:
            logger.error(f"Failed to save metrics: {e}")
    
    def load_metrics(self) -> Dict[str, Any]:
        """Load metrics from file."""
        try:
            if self.metrics_file.exists():
                with open(self.metrics_file, 'r') as f:
                    return json.load(f)
            return {}
        except Exception as e:
            logger.error(f"Failed to load metrics: {e}")
            return {}
    
    def _metrics_to_dict(self, metrics: ModelMetrics) -> Dict[str, Any]:
        """Convert ModelMetrics to dictionary."""
        return {
            'accuracy': metrics.accuracy,
            'precision': metrics.precision,
            'recall': metrics.recall,
            'f1_score': metrics.f1_score,
            'roc_auc': metrics.roc_auc,
            'prediction_count': metrics.prediction_count,
            'error_count': metrics.error_count,
            'avg_response_time': metrics.avg_response_time
        }
    
    def _system_metrics_to_dict(self, metrics: SystemMetrics) -> Dict[str, Any]:
        """Convert SystemMetrics to dictionary."""
        return {
            'cpu_usage': metrics.cpu_usage,
            'memory_usage': metrics.memory_usage,
            'disk_usage': metrics.disk_usage,
            'network_io': metrics.network_io,
            'uptime': metrics.uptime
        }
    
    def start_metrics_server(self, port: int = 8001):
        """Start Prometheus metrics server."""
        try:
            start_http_server(port, registry=self.registry)
            logger.info(f"Metrics server started on port {port}")
        except Exception as e:
            logger.error(f"Failed to start metrics server: {e}")
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get metrics summary."""
        return {
            'timestamp': datetime.now().isoformat(),
            'model_metrics': self.model_metrics,
            'system_metrics': self.system_metrics,
            'total_requests': sum(self.request_count._value.sum() for _ in [1]),
            'total_predictions': sum(self.predictions_total._value.sum() for _ in [1])
        }


class AlertManager:
    """Manages alerts and notifications."""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics_collector = metrics_collector
        self.alert_thresholds = {
            'cpu_usage': 80.0,
            'memory_usage': 85.0,
            'disk_usage': 90.0,
            'model_accuracy': 0.7,
            'error_rate': 0.05,
            'response_time': 5.0
        }
    
    def check_alerts(self) -> List[Dict[str, Any]]:
        """Check for alert conditions."""
        alerts = []
        
        # Check system metrics
        if self.metrics_collector.system_metrics:
            system_metrics = self.metrics_collector.system_metrics
            
            if system_metrics.cpu_usage > self.alert_thresholds['cpu_usage']:
                alerts.append({
                    'type': 'system',
                    'metric': 'cpu_usage',
                    'value': system_metrics.cpu_usage,
                    'threshold': self.alert_thresholds['cpu_usage'],
                    'severity': 'warning'
                })
            
            if system_metrics.memory_usage > self.alert_thresholds['memory_usage']:
                alerts.append({
                    'type': 'system',
                    'metric': 'memory_usage',
                    'value': system_metrics.memory_usage,
                    'threshold': self.alert_thresholds['memory_usage'],
                    'severity': 'critical'
                })
            
            if system_metrics.disk_usage > self.alert_thresholds['disk_usage']:
                alerts.append({
                    'type': 'system',
                    'metric': 'disk_usage',
                    'value': system_metrics.disk_usage,
                    'threshold': self.alert_thresholds['disk_usage'],
                    'severity': 'critical'
                })
        
        # Check model metrics
        for model_name, metrics in self.metrics_collector.model_metrics.items():
            if metrics.accuracy < self.alert_thresholds['model_accuracy']:
                alerts.append({
                    'type': 'model',
                    'model_name': model_name,
                    'metric': 'accuracy',
                    'value': metrics.accuracy,
                    'threshold': self.alert_thresholds['model_accuracy'],
                    'severity': 'warning'
                })
            
            error_rate = metrics.error_count / metrics.prediction_count if metrics.prediction_count > 0 else 0
            if error_rate > self.alert_thresholds['error_rate']:
                alerts.append({
                    'type': 'model',
                    'model_name': model_name,
                    'metric': 'error_rate',
                    'value': error_rate,
                    'threshold': self.alert_thresholds['error_rate'],
                    'severity': 'warning'
                })
            
            if metrics.avg_response_time > self.alert_thresholds['response_time']:
                alerts.append({
                    'type': 'model',
                    'model_name': model_name,
                    'metric': 'response_time',
                    'value': metrics.avg_response_time,
                    'threshold': self.alert_thresholds['response_time'],
                    'severity': 'warning'
                })
        
        return alerts
    
    def send_alert(self, alert: Dict[str, Any]):
        """Send alert notification."""
        logger.warning(f"Alert triggered: {alert}")
        # Here you would implement actual alerting (email, Slack, etc.)
        # For now, just log the alert


# Global metrics collector
metrics_collector = MetricsCollector()
alert_manager = AlertManager(metrics_collector)

