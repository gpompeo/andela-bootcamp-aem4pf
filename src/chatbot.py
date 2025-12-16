#!/usr/bin/env python3
"""E-Commerce Chatbot with Multi-Agent Orchestration

Main chatbot application with CLI interface. Orchestrates Product Genius and
Order Agent using LangGraph supervisor pattern for autonomous routing.

Usage:
    python src/chatbot.py
"""

from typing import Optional
import sys
import os

from langchain_core.messages import HumanMessage, AIMessage
from src.orchestration.graph import chatbot_graph
from src.observability.langfuse_config import get_langfuse_manager
from src.utils.logger import setup_logger
from src.config import get_settings

# Setup logger for debug/error messages
logger = setup_logger(__name__)

# Import propagate_attributes for Langfuse v3 context
try:
    from langfuse import propagate_attributes
    LANGFUSE_V3_AVAILABLE = True
except ImportError:
    LANGFUSE_V3_AVAILABLE = False
    propagate_attributes = None


class EcommerceChatbot:
    """E-Commerce chatbot with dual-agent orchestration

    Features:
    - Product Genius Agent: RAG-powered product search
    - Order Agent: Context-aware order processing
    - Autonomous routing via LangGraph supervisor
    - Optional Langfuse observability
    """

    def __init__(self, user_id: Optional[str] = None):
        """Initialize chatbot instance

        Args:
            user_id: Optional user identifier for session tracking
        """
        self.graph = chatbot_graph
        self.langfuse = get_langfuse_manager()
        self.session_id = self.langfuse.create_session(user_id)
        self.conversation_history = []
        self.last_trace_id = None  # Store trace ID for Langfuse score linking

        print(f"\n{'='*60}")
        print("E-Commerce Chatbot - Multi-Agent System")
        print(f"{'='*60}")
        print(f"Session: {self.session_id}")
        print(f"User: {user_id or 'anonymous'}")
        print(f"{'='*60}\n")

    def chat(self, user_message: str) -> str:
        """Process user message and return agent response

        Args:
            user_message: User's input message

        Returns:
            Agent's response string
        """
        # Add user message to history
        user_msg = HumanMessage(content=user_message)
        self.conversation_history.append(user_msg)

        # Prepare initial state for graph
        initial_state = {
            "messages": self.conversation_history.copy(),
            "current_agent": "supervisor",
            "next_action": "continue"
        }

        try:
            # Get Langfuse callback handler for this conversation turn
            callback_handler = self.langfuse.get_callback_handler(
                trace_name=f"chat_{self.session_id}",
                agent_name="chatbot",
                metadata={"user_message": user_message}
            )

            # Prepare config - Langfuse v3 uses metadata keys for session/user tracking
            config = {}
            if callback_handler:
                # v3 API: Pass session/user context via metadata keys
                config["callbacks"] = [callback_handler]
                config["metadata"] = {
                    "langfuse_session_id": self.session_id,
                    "langfuse_user_id": self.langfuse.current_user_id or "anonymous",
                    "langfuse_tags": ["chatbot", "ecommerce", "dual-agent"]
                }

            # Use streaming to stop after first agent response
            # We collect ALL messages (including tool calls/responses) to maintain
            # complete conversation context for subsequent turns, then continue consuming
            # the stream to properly close Langfuse traces

            response_collected = None
            accumulated_messages = []  # Collect all new messages from this turn
            stop_collecting = False  # Flag to ignore events after first response
            supervisor_routed_to_end = False  # Track if supervisor ended conversation

            # Stream events from the graph execution with recursion_limit
            # Each turn can involve: Supervisor → Agent → Tools → Agent → Supervisor (5 steps)
            # Multiple tool calls or re-routing can add more steps
            if callback_handler and LANGFUSE_V3_AVAILABLE and propagate_attributes:
                # v3: Use propagate_attributes context manager for nested traces
                with propagate_attributes(
                    user_id=self.langfuse.current_user_id or "anonymous",
                    session_id=self.session_id,
                    tags=["chatbot", "ecommerce", "dual-agent"]
                ):
                    settings = get_settings()
                    for event in self.graph.stream(initial_state, config={**config, "recursion_limit": settings.recursion_limit}):
                        # Extract node name and state from event
                        # LangGraph stream format: {node_name: state_update}
                        for node_name, state_update in event.items():
                            # Check if supervisor routed to END (goodbye case)
                            if node_name == "supervisor" and state_update.get("next_action") == "end":
                                supervisor_routed_to_end = True
                                stop_collecting = True

                            # Only collect messages until we have our response
                            if not stop_collecting:
                                # Collect ALL new messages from this event
                                new_messages = state_update.get("messages", [])
                                accumulated_messages.extend(new_messages)

                                # Check if this is an agent response (not supervisor, not tools)
                                if node_name in ["product_genius", "order_agent"]:
                                    for msg in new_messages:
                                        if isinstance(msg, AIMessage) and msg.content and msg.content.strip():
                                            # Found a meaningful agent response - save it!
                                            response_collected = msg.content
                                            stop_collecting = True  # Stop collecting but keep consuming stream
                                            break
            else:
                # Fallback: Without propagate_attributes
                settings = get_settings()
                fallback_config = {**(config if callback_handler else {}), "recursion_limit": settings.recursion_limit}
                for event in self.graph.stream(initial_state, config=fallback_config):
                    for node_name, state_update in event.items():
                        # Check if supervisor routed to END (goodbye case)
                        if node_name == "supervisor" and state_update.get("next_action") == "end":
                            supervisor_routed_to_end = True
                            stop_collecting = True

                        # Only collect messages until we have our response
                        if not stop_collecting:
                            # Collect ALL new messages from this event
                            new_messages = state_update.get("messages", [])
                            accumulated_messages.extend(new_messages)

                            # Check if this is an agent response
                            if node_name in ["product_genius", "order_agent"]:
                                for msg in new_messages:
                                    if isinstance(msg, AIMessage) and msg.content and msg.content.strip():
                                        response_collected = msg.content
                                        stop_collecting = True  # Stop collecting but keep consuming stream
                                        break

            # Update conversation history with ALL accumulated messages (tool calls, tool responses, agent responses)
            # This ensures complete context for next turn
            self.conversation_history.extend(accumulated_messages)

            # Store trace_id from callback handler for Langfuse score linking
            if callback_handler and hasattr(callback_handler, 'last_trace_id'):
                self.last_trace_id = callback_handler.last_trace_id

            if response_collected:
                return response_collected
            elif supervisor_routed_to_end:
                # User said goodbye - supervisor routed to END
                # Add farewell message to conversation history so it can be restarted
                goodbye_msg = "Thank you for shopping with us! Have a great day!"
                self.conversation_history.append(AIMessage(content=goodbye_msg))
                return goodbye_msg
            else:
                # Fallback if no valid response found
                return "I apologize, I couldn't process that request. Could you rephrase?"

        except Exception as e:
            error_msg = f"Error processing message: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return "I encountered an error processing your request. Please try again."

    def run_cli(self):
        """Run chatbot in command-line interface mode

        Provides interactive chat loop with commands:
        - 'quit' or 'exit': End session
        - 'history': View conversation history
        - 'clear': Clear screen
        - Any other text: Send as message to chatbot
        """
        print("Welcome to the E-Commerce Chatbot!")
        print("\nCommands:")
        print("  - Type your message to chat")
        print("  - 'history' to view conversation")
        print("  - 'clear' to clear screen")
        print("  - 'quit' or 'exit' to end session\n")

        while True:
            try:
                # Get user input
                user_input = input("\n\033[1;34mYou:\033[0m ").strip()

                if not user_input:
                    continue

                # Handle commands
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n\033[1;32mThank you for shopping with us! Goodbye!\033[0m\n")
                    self.langfuse.end_session()
                    break

                if user_input.lower() == 'history':
                    self._print_history()
                    continue

                if user_input.lower() == 'clear':
                    # Clear screen (works on Unix/Linux/Mac and Windows)
                    import os
                    os.system('clear' if os.name == 'posix' else 'cls')
                    continue

                # Process chat message
                response = self.chat(user_input)

                # Print response with formatting
                print(f"\n\033[1;32mAssistant:\033[0m {response}")

            except KeyboardInterrupt:
                print("\n\n\033[1;33mSession interrupted. Goodbye!\033[0m\n")
                self.langfuse.end_session()
                sys.exit(0)

            except Exception as e:
                print(f"\n\033[1;31mError:\033[0m {str(e)}\n")
                print("Please try again or type 'quit' to exit.")

    def _print_history(self):
        """Print formatted conversation history"""
        print(f"\n{'='*60}")
        print("CONVERSATION HISTORY")
        print(f"{'='*60}\n")

        if not self.conversation_history:
            print("No conversation history yet.\n")
            return

        for msg in self.conversation_history:
            if isinstance(msg, HumanMessage):
                print(f"\033[1;34mYou:\033[0m {msg.content}\n")
            elif isinstance(msg, AIMessage) and msg.content:
                # Only show AIMessages with actual content (skip tool calls)
                print(f"\033[1;32mAssistant:\033[0m {msg.content}\n")

        print(f"{'='*60}\n")


def main():
    """Main entry point for chatbot CLI"""
    print("\n\033[1;36m╔════════════════════════════════════════════════╗")
    print("║   E-Commerce Chatbot - AI Shopping Assistant   ║")
    print("╚════════════════════════════════════════════════╝\033[0m\n")

    # Get user name (optional)
    user_name = input("Enter your name (or press Enter for anonymous): ").strip()

    # Create chatbot instance
    chatbot = EcommerceChatbot(user_id=user_name if user_name else None)

    # Run CLI
    chatbot.run_cli()


if __name__ == "__main__":
    main()
