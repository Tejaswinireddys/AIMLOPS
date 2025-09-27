"""
Logging configuration for the customer churn prediction system.

This module provides structured logging with different levels,
formatters, and handlers for various components.
"""

import logging
import logging.config
import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import structlog
from pythonjsonlogger import jsonlogger


class StructuredLogger:
    """Structured logger for the application."""
    
    def __init__(self, name: str, config_path: Optional[str] = None):
        self.name = name
        self.config = self._load_config(config_path)
        self.logger = self._setup_logger()
    
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load logging configuration."""
        default_config = {
            'version': 1,
            'disable_existing_loggers': False,
            'formatters': {
                'standard': {
                    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                },
                'json': {
                    '()': jsonlogger.JsonFormatter,
                    'format': '%(asctime)s %(name)s %(levelname)s %(message)s'
                },
                'detailed': {
                    'format': '%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s'
                }
            },
            'handlers': {
                'console': {
                    'class': 'logging.StreamHandler',
                    'level': 'INFO',
                    'formatter': 'standard',
                    'stream': 'ext://sys.stdout'
                },
                'file': {
                    'class': 'logging.handlers.RotatingFileHandler',
                    'level': 'DEBUG',
                    'formatter': 'json',
                    'filename': 'logs/application.log',
                    'maxBytes': 10485760,  # 10MB
                    'backupCount': 5
                },
                'error_file': {
                    'class': 'logging.handlers.RotatingFileHandler',
                    'level': 'ERROR',
                    'formatter': 'detailed',
                    'filename': 'logs/error.log',
                    'maxBytes': 10485760,  # 10MB
                    'backupCount': 5
                }
            },
            'loggers': {
                '': {  # root logger
                    'handlers': ['console', 'file'],
                    'level': 'INFO',
                    'propagate': False
                },
                'src': {
                    'handlers': ['console', 'file'],
                    'level': 'DEBUG',
                    'propagate': False
                },
                'uvicorn': {
                    'handlers': ['console', 'file'],
                    'level': 'INFO',
                    'propagate': False
                },
                'fastapi': {
                    'handlers': ['console', 'file'],
                    'level': 'INFO',
                    'propagate': False
                }
            }
        }
        
        if config_path and Path(config_path).exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
                default_config.update(config)
        
        return default_config
    
    def _setup_logger(self) -> logging.Logger:
        """Setup structured logger."""
        # Create logs directory
        Path('logs').mkdir(exist_ok=True)
        
        # Configure logging
        logging.config.dictConfig(self.config)
        
        # Setup structlog
        structlog.configure(
            processors=[
                structlog.stdlib.filter_by_level,
                structlog.stdlib.add_logger_name,
                structlog.stdlib.add_log_level,
                structlog.stdlib.PositionalArgumentsFormatter(),
                structlog.processors.TimeStamper(fmt="iso"),
                structlog.processors.StackInfoRenderer(),
                structlog.processors.format_exc_info,
                structlog.processors.UnicodeDecoder(),
                structlog.processors.JSONRenderer()
            ],
            context_class=dict,
            logger_factory=structlog.stdlib.LoggerFactory(),
            wrapper_class=structlog.stdlib.BoundLogger,
            cache_logger_on_first_use=True,
        )
        
        return structlog.get_logger(self.name)
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self.logger.info(message, **kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.logger.debug(message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.logger.warning(message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self.logger.error(message, **kwargs)
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self.logger.critical(message, **kwargs)


class ModelLogger:
    """Specialized logger for model operations."""
    
    def __init__(self):
        self.logger = StructuredLogger("model")
    
    def log_training_start(self, model_name: str, dataset_size: int, **kwargs):
        """Log model training start."""
        self.logger.info(
            "Model training started",
            model_name=model_name,
            dataset_size=dataset_size,
            **kwargs
        )
    
    def log_training_complete(self, model_name: str, metrics: Dict[str, float], **kwargs):
        """Log model training completion."""
        self.logger.info(
            "Model training completed",
            model_name=model_name,
            metrics=metrics,
            **kwargs
        )
    
    def log_prediction(self, customer_id: str, prediction: bool, probability: float, **kwargs):
        """Log model prediction."""
        self.logger.info(
            "Prediction made",
            customer_id=customer_id,
            prediction=prediction,
            probability=probability,
            **kwargs
        )
    
    def log_model_error(self, error: str, **kwargs):
        """Log model error."""
        self.logger.error(
            "Model error occurred",
            error=error,
            **kwargs
        )


class APILogger:
    """Specialized logger for API operations."""
    
    def __init__(self):
        self.logger = StructuredLogger("api")
    
    def log_request(self, method: str, path: str, status_code: int, response_time: float, **kwargs):
        """Log API request."""
        self.logger.info(
            "API request",
            method=method,
            path=path,
            status_code=status_code,
            response_time=response_time,
            **kwargs
        )
    
    def log_error(self, error: str, status_code: int, **kwargs):
        """Log API error."""
        self.logger.error(
            "API error",
            error=error,
            status_code=status_code,
            **kwargs
        )
    
    def log_health_check(self, status: str, **kwargs):
        """Log health check."""
        self.logger.info(
            "Health check",
            status=status,
            **kwargs
        )


class DataLogger:
    """Specialized logger for data operations."""
    
    def __init__(self):
        self.logger = StructuredLogger("data")
    
    def log_data_collection(self, source: str, records_count: int, **kwargs):
        """Log data collection."""
        self.logger.info(
            "Data collected",
            source=source,
            records_count=records_count,
            **kwargs
        )
    
    def log_data_processing(self, step: str, records_count: int, **kwargs):
        """Log data processing step."""
        self.logger.info(
            "Data processing step",
            step=step,
            records_count=records_count,
            **kwargs
        )
    
    def log_data_quality_issue(self, issue: str, severity: str, **kwargs):
        """Log data quality issue."""
        self.logger.warning(
            "Data quality issue",
            issue=issue,
            severity=severity,
            **kwargs
        )


# Global logger instances
model_logger = ModelLogger()
api_logger = APILogger()
data_logger = DataLogger()


def get_logger(name: str) -> StructuredLogger:
    """Get a structured logger instance."""
    return StructuredLogger(name)


def setup_logging(config_path: Optional[str] = None):
    """Setup application logging."""
    # Create logs directory
    Path('logs').mkdir(exist_ok=True)
    
    # Setup root logger
    logger = StructuredLogger("root", config_path)
    
    return logger

