"""Observability module for chatbot tracing and monitoring

Provides Langfuse integration for session tracking and trace management.
"""

from src.observability.langfuse_config import get_langfuse_manager

__all__ = ["get_langfuse_manager"]
