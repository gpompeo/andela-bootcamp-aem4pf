"""Langfuse configuration and integration for observability

Provides session tracking, trace naming, and event logging for the chatbot.
Langfuse is optional - if credentials not provided, operates in no-op mode.
"""

from typing import Optional, Any
from datetime import datetime, UTC
from src.config import get_settings
from src.utils.logger import setup_logger
import threading

# Setup logger for observability tracking
logger = setup_logger(__name__)

# Lazy import Langfuse to make it optional
try:
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler  # v3 import path
    LANGFUSE_AVAILABLE = True
except ImportError:
    LANGFUSE_AVAILABLE = False
    CallbackHandler = None  # Define as None when not available
    logger.info("Langfuse module not available - observability disabled")


class LangfuseManager:
    """Manages Langfuse observability for chatbot sessions

    Provides session tracking, trace naming, and event logging.
    Gracefully degrades to no-op mode if Langfuse not configured.
    """

    def __init__(self):
        settings = get_settings()
        self.enabled = LANGFUSE_AVAILABLE and settings.has_langfuse()

        if self.enabled:
            self.langfuse = Langfuse(
                public_key=settings.LANGFUSE_PUBLIC_KEY,
                secret_key=settings.LANGFUSE_SECRET_KEY,
                host=settings.LANGFUSE_BASE_URL
            )
            logger.info("Langfuse observability enabled")
        else:
            self.langfuse = None
            if not LANGFUSE_AVAILABLE:
                logger.info("Langfuse not installed - install with: pip install langfuse")
            else:
                logger.info("Langfuse credentials not configured - observability disabled")

        self.current_session_id: Optional[str] = None
        self.current_user_id: Optional[str] = None

    def create_session(self, user_id: Optional[str] = None) -> str:
        """Create new Langfuse session

        Args:
            user_id: Optional user identifier

        Returns:
            Session ID string
        """
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        session_id = f"session_{timestamp}"
        self.current_session_id = session_id
        self.current_user_id = user_id or "anonymous"

        if self.enabled:
            logger.info(f"Langfuse session created: {session_id} (user: {self.current_user_id})")

        return session_id

    def get_callback_handler(
        self,
        trace_name: str,
        agent_name: Optional[str] = None,
        metadata: Optional[dict] = None
    ) -> Optional[CallbackHandler]:
        """Create Langfuse callback handler for tracing (v3 API)

        Args:
            trace_name: Base name for the trace
            agent_name: Agent name for tagging
            metadata: Additional metadata to attach

        Returns:
            CallbackHandler if enabled, None otherwise
        """
        if not self.enabled:
            return None

        # Langfuse v3: CallbackHandler() takes no constructor parameters
        # Session/user context is set via:
        # 1. propagate_attributes() context manager (recommended for nested traces)
        # 2. metadata keys in config: langfuse_session_id, langfuse_user_id, langfuse_tags
        handler = CallbackHandler()

        return handler

    def log_agent_handoff(
        self,
        from_agent: str,
        to_agent: str,
        reason: str
    ):
        """Log agent handoff event

        Args:
            from_agent: Agent handing off
            to_agent: Agent receiving control
            reason: Reason for handoff
        """
        if not self.enabled:
            return

        self.langfuse.trace(
            name=f"handoff_{from_agent}_to_{to_agent}",
            session_id=self.current_session_id,
            user_id=self.current_user_id,
            metadata={
                "event_type": "agent_handoff",
                "from_agent": from_agent,
                "to_agent": to_agent,
                "reason": reason
            }
        )

    def log_tool_call(
        self,
        tool_name: str,
        agent_name: str,
        inputs: dict,
        outputs: str,
        success: bool
    ):
        """Log tool execution event

        Args:
            tool_name: Name of tool executed
            agent_name: Agent that called the tool
            inputs: Tool input parameters
            outputs: Tool output/result
            success: Whether execution succeeded
        """
        if not self.enabled:
            return

        self.langfuse.span(
            name=f"tool_{tool_name}",
            session_id=self.current_session_id,
            user_id=self.current_user_id,
            metadata={
                "event_type": "tool_call",
                "tool": tool_name,
                "agent": agent_name,
                "success": success,
                "inputs": inputs
            },
            input=inputs,
            output=outputs
        )

    def end_session(self):
        """Finalize session tracking and flush traces"""
        if not self.enabled:
            return

        logger.info(f"Langfuse flushing traces for session: {self.current_session_id}")
        self.langfuse.flush()


# Global manager instance (singleton with thread safety)
_langfuse_manager = None
_langfuse_manager_lock = threading.Lock()


def get_langfuse_manager() -> LangfuseManager:
    """Get or create global LangfuseManager instance (thread-safe)

    Uses double-check locking pattern to ensure thread safety
    while minimizing lock acquisition overhead.

    Returns:
        Singleton LangfuseManager instance
    """
    global _langfuse_manager
    if _langfuse_manager is None:
        with _langfuse_manager_lock:
            if _langfuse_manager is None:
                _langfuse_manager = LangfuseManager()
    return _langfuse_manager
