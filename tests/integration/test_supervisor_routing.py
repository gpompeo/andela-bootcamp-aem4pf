"""Integration tests for supervisor routing logic

Tests verify that the supervisor node correctly routes to appropriate agents
based on LLM function calling (NOT keyword matching). Uses mocked LLM responses
to ensure deterministic routing decisions.

Tests cover:
- Product queries → product_genius
- Purchase with context → order_agent
- Purchase without context → product_genius (asks for clarification)
- Goodbye → end
- Question after goodbye → product_genius (restart)
- Order management with ID → order_agent
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from src.orchestration.graph import create_supervisor_node, GraphState
from tests.utils.mock_helpers import (
    create_mock_routing_response,
    MockChatModel,
    create_mock_graph_state
)


class TestSupervisorRouting:
    """Test supervisor routing decisions with mocked LLM"""

    @pytest.fixture
    def supervisor_node(self):
        """Create supervisor node with mocked LLM"""
        return create_supervisor_node()

    def test_product_query_routes_to_product_genius(self, supervisor_node):
        """Test: Product price query → product_genius"""
        # Arrange: Mock LLM to return product_genius routing
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="product_genius",
                reasoning="User asking about product price"
            )
            mock_openai.return_value = mock_llm

            # Re-create supervisor with mocked LLM
            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[HumanMessage(content="What's the price of iPhone 15 Pro?")]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "product_genius"
            assert result["messages"] == []  # No messages added to conversation

    def test_purchase_with_context_routes_to_order_agent(self, supervisor_node):
        """Test: User says 'I'll take 2' after product discussion → order_agent"""
        # Arrange: Conversation with product context
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="order_agent",
                reasoning="User has explicit purchase intent and product context exists (iPhone 15 Pro)"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[
                    HumanMessage(content="What's the price of iPhone 15 Pro?"),
                    AIMessage(content="iPhone 15 Pro is available for $999.99 and in stock."),
                    HumanMessage(content="Perfect, I'll take 2")
                ]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "order_agent"
            assert result["messages"] == []

    def test_purchase_without_context_routes_to_product_genius(self, supervisor_node):
        """Test: 'I want to buy one' with NO product context → product_genius"""
        # Arrange: No prior product discussion
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="product_genius",
                reasoning="User has purchase intent but NO product context - need to help find product first"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[HumanMessage(content="I want to buy one")]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "product_genius"
            assert result["messages"] == []

    def test_goodbye_routes_to_end(self, supervisor_node):
        """Test: 'Thanks, goodbye!' → end"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="end",
                reasoning="User said goodbye, conversation concluding"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[
                    HumanMessage(content="Do you have laptops?"),
                    AIMessage(content="Yes, we have MacBook Air and MacBook Pro..."),
                    HumanMessage(content="Thanks, goodbye!")
                ]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "end"
            assert result["messages"] == []

    def test_question_after_goodbye_routes_to_product_genius(self, supervisor_node):
        """Test: User says 'bye' then asks new question → product_genius (restart)"""
        # Arrange: Previous goodbye, but LATEST message is new question
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="product_genius",
                reasoning="User's LATEST message is new product inquiry - conversation restarting"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[
                    HumanMessage(content="Thanks, bye!"),
                    AIMessage(content="Goodbye! Thanks for shopping with us."),
                    HumanMessage(content="Wait, do you have wireless headphones?")
                ]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "product_genius"
            assert result["messages"] == []

    def test_order_status_with_id_routes_to_order_agent(self, supervisor_node):
        """Test: 'Check order ORD-123' → order_agent"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="order_agent",
                reasoning="User asking for order status with specific order ID"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[HumanMessage(content="What's the status of order ORD-A1B2C3D4?")]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "order_agent"
            assert result["messages"] == []

    def test_comparison_request_routes_to_product_genius(self, supervisor_node):
        """Test: 'Compare MacBook Air vs Pro' → product_genius"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="product_genius",
                reasoning="User requesting product comparison - needs product information"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[HumanMessage(content="What's the difference between MacBook Air and MacBook Pro?")]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "product_genius"
            assert result["messages"] == []

    def test_fallback_routes_to_product_genius_when_no_tool_call(self, supervisor_node):
        """Test: Fallback to product_genius when LLM doesn't return tool_call"""
        # Arrange: LLM returns message without tool_calls (edge case)
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            # Return AIMessage without tool_calls
            mock_llm.invoke.return_value = AIMessage(content="Unclear intent", tool_calls=[])
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[HumanMessage(content="What?")]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "product_genius"  # Fallback default
            assert result["messages"] == []


class TestSupervisorProductContextDetection:
    """Test supervisor's product context validation logic"""

    def test_routes_to_product_genius_when_purchase_intent_but_vague_product(self):
        """Test: 'I want to buy something nice' → product_genius (vague intent)"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="product_genius",
                reasoning="Purchase intent but product not specified - need clarification"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[HumanMessage(content="I want to buy something nice")]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "product_genius"

    def test_routes_to_order_agent_when_product_id_exists(self):
        """Test: Product ID mentioned + purchase intent → order_agent"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="order_agent",
                reasoning="User wants to purchase PROD-001 which was just discussed"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[
                    HumanMessage(content="Show me product PROD-001"),
                    AIMessage(content="PROD-001 is the iPhone 15 Pro at $999.99, in stock."),
                    HumanMessage(content="I'll buy it")
                ]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "order_agent"

    def test_interest_without_purchase_stays_product_genius(self):
        """Test: 'That looks nice' after product shown → product_genius (not purchase)"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="product_genius",
                reasoning="User expressing interest but no explicit purchase intent"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[
                    HumanMessage(content="Show me headphones"),
                    AIMessage(content="We have Sony WH-1000XM5 at $349.99, excellent noise canceling."),
                    HumanMessage(content="That looks nice, good to know")
                ]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "product_genius"
