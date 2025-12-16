"""Mock helpers for testing LangChain components

Provides utilities for mocking OpenAI ChatModel responses with tool calls
and routing decisions. Enables deterministic testing without API calls.

Usage:
    mock_llm = create_mock_llm_with_responses({
        "price of iphone": "iPhone 15 Pro costs $999.99",
        "i'll take": mock_tool_call("route_to_agent", {"agent": "order_agent"})
    })
"""

from unittest.mock import MagicMock
from typing import Dict, List, Any, Union
from langchain_core.messages import AIMessage, ToolCall
from datetime import datetime, UTC
from src.models import OrderModel


def create_mock_ai_message(
    content: str = "",
    tool_calls: List[ToolCall] = None
) -> AIMessage:
    """Create mock AIMessage for testing

    Args:
        content: Message content
        tool_calls: Optional list of tool calls

    Returns:
        AIMessage instance
    """
    return AIMessage(
        content=content,
        tool_calls=tool_calls or []
    )


def create_mock_tool_call(
    name: str,
    args: Dict[str, Any],
    tool_call_id: str = "test_call_123"
) -> ToolCall:
    """Create mock ToolCall for testing

    Args:
        name: Tool function name (e.g., "route_to_agent", "search_products")
        args: Tool arguments dict
        tool_call_id: Unique identifier

    Returns:
        ToolCall dict
    """
    return {
        "name": name,
        "args": args,
        "id": tool_call_id,
        "type": "tool_call"
    }


def create_mock_routing_response(
    agent: str,
    reasoning: str = "Test routing decision"
) -> AIMessage:
    """Create mock supervisor routing response

    Args:
        agent: Target agent ("product_genius", "order_agent", "end")
        reasoning: Routing decision reasoning

    Returns:
        AIMessage with route_to_agent tool call
    """
    tool_call = create_mock_tool_call(
        name="route_to_agent",
        args={"agent": agent, "reasoning": reasoning}
    )
    return create_mock_ai_message(content="", tool_calls=[tool_call])


class MockChatModel:
    """Mock ChatOpenAI that returns pre-configured responses

    Enables pattern-based response mocking without real API calls.

    Example:
        mock = MockChatModel({
            "price": AIMessage(content="$999.99"),
            "i'll take": create_mock_routing_response("order_agent")
        })
        response = mock.invoke([HumanMessage(content="What's the price?")])
        # Returns: AIMessage(content="$999.99")
    """

    def __init__(self, response_map: Dict[str, Union[AIMessage, str]]):
        """Initialize with response mapping

        Args:
            response_map: Dict mapping keyword patterns to responses
                         Values can be AIMessage or str (converted to AIMessage)
        """
        self.response_map = {}
        for pattern, response in response_map.items():
            if isinstance(response, str):
                self.response_map[pattern] = create_mock_ai_message(content=response)
            else:
                self.response_map[pattern] = response

        self.call_count = 0
        self.call_history: List[Any] = []

    def invoke(self, messages: List[Any], *args, **kwargs) -> AIMessage:
        """Mock invoke method

        Args:
            messages: List of messages (BaseMessage instances)

        Returns:
            AIMessage based on pattern matching last user message
        """
        self.call_count += 1
        self.call_history.append(messages)

        # Get last message content
        if not messages:
            return create_mock_ai_message(content="No messages provided")

        last_message = messages[-1]
        content = getattr(last_message, 'content', str(last_message)).lower()

        # Match patterns
        for pattern, response in self.response_map.items():
            if pattern.lower() in content:
                return response

        # Default response if no pattern matches
        return create_mock_ai_message(content="I don't understand that query.")

    def bind_tools(self, tools, **kwargs):
        """Mock bind_tools method

        Returns self to maintain chainability
        """
        self.bound_tools = tools
        return self

    def with_structured_output(self, schema, **kwargs):
        """Mock with_structured_output method"""
        return self


def create_mock_product_genius_response(product_name: str, price: float, in_stock: bool = True) -> AIMessage:
    """Create mock Product Genius agent response

    Args:
        product_name: Product name
        price: Product price
        in_stock: Stock availability

    Returns:
        AIMessage with product details
    """
    stock_msg = "in stock" if in_stock else "out of stock"
    content = f"{product_name} is {stock_msg} at ${price:.2f}. Would you like to purchase it?"
    return create_mock_ai_message(content=content)


def create_mock_order_agent_response(order_id: str, product_name: str, quantity: int) -> AIMessage:
    """Create mock Order Agent response

    Args:
        order_id: Generated order ID
        product_name: Product name
        quantity: Order quantity

    Returns:
        AIMessage with order confirmation
    """
    content = f"Order created! Order ID: {order_id}. {quantity}x {product_name}. Total: confirmed."
    return create_mock_ai_message(content=content)


def mock_supervisor_routing_logic(user_message: str, has_product_context: bool = False) -> str:
    """Deterministic supervisor routing logic for testing

    Mimics real supervisor behavior without LLM calls.

    Args:
        user_message: User's message
        has_product_context: Whether product was discussed

    Returns:
        Agent name: "product_genius", "order_agent", or "end"
    """
    msg_lower = user_message.lower()

    # Goodbye detection
    if any(word in msg_lower for word in ["bye", "goodbye", "thanks", "thank you"]):
        # But only route to end if no new question
        if "?" not in msg_lower and "what" not in msg_lower:
            return "end"

    # Purchase intent detection
    purchase_keywords = ["i'll take", "buy", "purchase", "order", "i'll get", "give me"]
    has_purchase_intent = any(keyword in msg_lower for keyword in purchase_keywords)

    if has_purchase_intent and has_product_context:
        return "order_agent"

    # Ambiguous purchase (no product context)
    if has_purchase_intent and not has_product_context:
        return "product_genius"  # Ask for clarification

    # Default: product queries
    return "product_genius"


def create_mock_graph_state(messages: List[Any] = None, current_agent: str = "supervisor") -> Dict[str, Any]:
    """Create mock LangGraph state for testing

    Args:
        messages: List of messages
        current_agent: Current agent name

    Returns:
        Dict representing graph state
    """
    return {
        "messages": messages or [],
        "current_agent": current_agent,
        "next_action": ""
    }


def create_mock_order(
    order_id: str = "ORD-TEST-12345",
    product_id: str = "PROD-MOCK",
    product_name: str = "Mock Product",
    quantity: int = 1,
    unit_price: float = 10.00,
    customer_name: str = "Test Customer",
    customer_email: str = "test@example.com",
    status: str = "pending"
) -> OrderModel:
    """Creates a mock OrderModel instance for testing purposes."""
    total_price = quantity * unit_price
    return OrderModel(
        order_id=order_id,
        product_id=product_id,
        product_name=product_name,
        quantity=quantity,
        unit_price=unit_price,
        total_price=total_price,
        customer_name=customer_name,
        customer_email=customer_email,
        created_at=datetime.now(UTC),
        status=status
    )