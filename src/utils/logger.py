"""
Logger utility for the Droplet Freezing Detection System.
Provides comprehensive logging functionality with configurable levels and outputs.
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str,
    level: int = logging.INFO,
    config: Optional[object] = None,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up a logger with file and console handlers.
    
    Args:
        name (str): Logger name
        level (int): Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        config (ConfigManager, optional): Configuration manager instance
        log_file (str, optional): Path to log file. If None, uses default based on name.
    
    Returns:
        logging.Logger: Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Clear any existing handlers
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    
    # Get logging configuration
    if config:
        logging_config = config.get_logging_config()
        console_logging = logging_config.get('console_logging', True)
        file_logging = logging_config.get('file_logging', True)
        max_log_size = logging_config.get('max_log_size', 10485760)  # 10MB
        backup_count = logging_config.get('backup_count', 5)
    else:
        console_logging = True
        file_logging = True
        max_log_size = 10485760  # 10MB
        backup_count = 5
    
    # Add console handler if enabled
    if console_logging:
        logger.addHandler(console_handler)
    
    # File handler
    if file_logging:
        if log_file is None:
            log_dir = Path("results/logs")
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"{name}.log"
        else:
            log_file = Path(log_file)
            log_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Use rotating file handler to prevent log files from growing too large
        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=max_log_size,
            backupCount=backup_count
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def log_processing_step(logger: logging.Logger, step_name: str, details: str = ""):
    """
    Log a processing step with consistent formatting.
    
    Args:
        logger (logging.Logger): Logger instance
        step_name (str): Name of the processing step
        details (str, optional): Additional details about the step
    """
    separator = "=" * 60
    logger.info(separator)
    logger.info(f"PROCESSING STEP: {step_name}")
    if details:
        logger.info(f"Details: {details}")
    logger.info(separator)


def log_performance_metrics(logger: logging.Logger, metrics: dict):
    """
    Log performance metrics in a structured format.
    
    Args:
        logger (logging.Logger): Logger instance
        metrics (dict): Dictionary of performance metrics
    """
    logger.info("Performance Metrics:")
    for metric_name, value in metrics.items():
        logger.info(f"  {metric_name}: {value}")


def log_error_with_context(logger: logging.Logger, error: Exception, context: str = ""):
    """
    Log an error with additional context information.
    
    Args:
        logger (logging.Logger): Logger instance
        error (Exception): The exception that occurred
        context (str, optional): Additional context about when/where the error occurred
    """
    error_msg = f"ERROR: {str(error)}"
    if context:
        error_msg = f"{error_msg} | Context: {context}"
    
    logger.error(error_msg)
    
    # Log the full traceback at debug level
    logger.debug("Full traceback:", exc_info=True)


class LoggerMixin:
    """
    Mixin class to provide logging functionality to other classes.
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the logger mixin.
        
        Args:
            logger (logging.Logger, optional): Logger instance. If None, creates a default logger.
        """
        if logger is None:
            self.logger = setup_logger(self.__class__.__name__)
        else:
            self.logger = logger
    
    def log_info(self, message: str):
        """Log an info message."""
        self.logger.info(message)
    
    def log_debug(self, message: str):
        """Log a debug message."""
        self.logger.debug(message)
    
    def log_warning(self, message: str):
        """Log a warning message."""
        self.logger.warning(message)
    
    def log_error(self, message: str, error: Optional[Exception] = None):
        """Log an error message with optional exception details."""
        if error:
            log_error_with_context(self.logger, error, message)
        else:
            self.logger.error(message)
    
    def log_step(self, step_name: str, details: str = ""):
        """Log a processing step."""
        log_processing_step(self.logger, step_name, details)
    
    def log_metrics(self, metrics: dict):
        """Log performance metrics."""
        log_performance_metrics(self.logger, metrics) 