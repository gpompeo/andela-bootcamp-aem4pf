"""Logging configuration for application-wide structured logging

Provides centralized logging setup with configurable levels and formatting.
User-facing CLI prints are kept separate from debug/diagnostic logging.

Usage:
    from src.utils.logger import setup_logger

    logger = setup_logger(__name__)
    logger.debug("Debug information")
    logger.info("Informational message")
    logger.warning("Warning message")
    logger.error("Error message")
"""

import logging
import sys
from typing import Optional


def setup_logger(
    name: str,
    level: Optional[str] = None,
    format_string: Optional[str] = None
) -> logging.Logger:
    """Configure structured logging for application

    Args:
        name: Logger name (typically __name__ of calling module)
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
               If None, reads from settings.log_level
        format_string: Custom format string (optional)

    Returns:
        Configured logger instance

    Example:
        logger = setup_logger(__name__)
        logger.info("Application started")
    """
    # Lazy import to avoid circular dependency
    from src.config import get_settings

    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers
    if logger.handlers:
        return logger

    # Determine log level
    if level is None:
        settings = get_settings()
        level = settings.log_level

    logger.setLevel(getattr(logging, level.upper()))

    # Create console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, level.upper()))

    # Create formatter
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

    formatter = logging.Formatter(format_string)
    handler.setFormatter(formatter)

    # Add handler to logger
    logger.addHandler(handler)

    # Prevent propagation to root logger (avoids duplicate logs)
    logger.propagate = False

    return logger
