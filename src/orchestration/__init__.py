"""LangGraph orchestration for multi-agent chatbot

Implements supervisor pattern for routing between Product Genius and Order Agent.
"""

from src.orchestration.graph import chatbot_graph

__all__ = ["chatbot_graph"]
