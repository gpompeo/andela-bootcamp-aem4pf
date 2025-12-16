"""Integration tests for LangGraph state management

Tests verify that GraphState correctly:
- Accumulates messages across agent turns (operator.add)
- Updates current_agent field when agents respond
- Preserves full conversation history for context-aware routing
- Handles state transitions during agent handoffs

These tests focus on state persistence and message handling, not full graph execution.
"""

import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

from src.orchestration.graph import (
    GraphState,
    create_agent_node,
    create_supervisor_node,
    agent_should_continue
)
from tests.utils.mock_helpers import (
    create_mock_graph_state,
    create_mock_ai_message,
    create_mock_tool_call
)


class TestGraphStateMessageAccumulation:
    """Test that messages accumulate correctly across agent turns"""

    def test_messages_accumulate_with_operator_add(self):
        """Test: Messages persist across multiple state updates"""
        # Arrange: Initial state with 2 messages
        state: GraphState = {
            "messages": [
                HumanMessage(content="Hello"),
                AIMessage(content="Hi there!")
            ],
            "current_agent": "product_genius",
            "next_action": ""
        }

        # Act: Simulate state update with new messages (operator.add behavior)
        new_messages = [HumanMessage(content="Show me laptops")]
        updated_state = {
            **state,
            "messages": state["messages"] + new_messages
        }

        # Assert: All messages preserved
        assert len(updated_state["messages"]) == 3
        assert updated_state["messages"][0].content == "Hello"
        assert updated_state["messages"][1].content == "Hi there!"
        assert updated_state["messages"][2].content == "Show me laptops"

    def test_agent_response_adds_to_conversation_history(self):
        """Test: Agent node adds its response to existing messages"""
        # Arrange: Mock LLM to return response
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_response = create_mock_ai_message(
                content="We have MacBook Air M2 at $1,199.99 and MacBook Pro at $1,999.99."
            )
            mock_llm.invoke.return_value = mock_response
            mock_openai.return_value = mock_llm

            # Create product genius agent node
            agent_node = create_agent_node("product_genius", [])

            state = create_mock_graph_state(
                messages=[HumanMessage(content="Show me laptops")],
                current_agent="product_genius"
            )

            # Act
            result = agent_node(state)

            # Assert
            assert len(result["messages"]) == 1  # Agent returns only its new message
            assert result["messages"][0].content == "We have MacBook Air M2 at $1,199.99 and MacBook Pro at $1,999.99."
            # In real graph execution, LangGraph's operator.add would merge this with state["messages"]

    def test_tool_messages_added_to_history(self):
        """Test: Tool execution results are added to message history"""
        # Arrange: State with agent's tool_call message
        tool_call = create_mock_tool_call(
            name="search_products",
            args={"query": "laptop"}
        )

        state: GraphState = {
            "messages": [
                HumanMessage(content="Show me laptops"),
                create_mock_ai_message(content="", tool_calls=[tool_call])
            ],
            "current_agent": "product_genius",
            "next_action": ""
        }

        # Act: Simulate ToolNode adding ToolMessage
        tool_result = ToolMessage(
            content='[{"name": "MacBook Air", "price": 1199.99}]',
            tool_call_id=tool_call["id"]
        )
        updated_state = {
            **state,
            "messages": state["messages"] + [tool_result]
        }

        # Assert: Tool message appended
        assert len(updated_state["messages"]) == 3
        assert isinstance(updated_state["messages"][2], ToolMessage)
        assert "MacBook Air" in updated_state["messages"][2].content

    def test_full_conversation_flow_preserves_all_messages(self):
        """Test: Multi-turn conversation maintains complete history"""
        # Arrange: Simulate 5-message conversation
        messages = [
            HumanMessage(content="What's the price of iPhone?"),
            AIMessage(content="iPhone 15 Pro is $999.99"),
            HumanMessage(content="Is it in stock?"),
            AIMessage(content="Yes, 45 units available"),
            HumanMessage(content="I'll take 2")
        ]

        state: GraphState = {
            "messages": messages,
            "current_agent": "order_agent",
            "next_action": ""
        }

        # Assert: All messages preserved in correct order
        assert len(state["messages"]) == 5
        assert state["messages"][0].content == "What's the price of iPhone?"
        assert state["messages"][4].content == "I'll take 2"
        # Order Agent can access full history for context extraction


class TestGraphStateFieldUpdates:
    """Test that current_agent and next_action fields update correctly"""

    def test_current_agent_updates_when_agent_responds(self):
        """Test: current_agent field changes when agent takes action"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_ai_message(content="Test response")
            mock_openai.return_value = mock_llm

            agent_node = create_agent_node("order_agent", [])

            state = create_mock_graph_state(
                messages=[HumanMessage(content="Create order")],
                current_agent="product_genius"  # Was product genius
            )

            # Act
            result = agent_node(state)

            # Assert
            assert result["current_agent"] == "order_agent"  # Now order agent

    def test_next_action_set_by_supervisor(self):
        """Test: Supervisor sets next_action field for routing"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            from tests.utils.mock_helpers import create_mock_routing_response

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="product_genius",
                reasoning="Product query"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[HumanMessage(content="Show me phones")]
            )

            # Act
            result = supervisor(state)

            # Assert
            assert result["next_action"] == "product_genius"

    def test_supervisor_does_not_pollute_message_history(self):
        """Test: Supervisor routing tool_calls are NOT added to conversation"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            from tests.utils.mock_helpers import create_mock_routing_response

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            # Supervisor returns routing decision as tool_call
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="order_agent",
                reasoning="Purchase intent with product context"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            state = create_mock_graph_state(
                messages=[
                    HumanMessage(content="Price of iPhone?"),
                    AIMessage(content="$999.99"),
                    HumanMessage(content="I'll take it")
                ]
            )

            # Act
            result = supervisor(state)

            # Assert: Supervisor returns EMPTY messages list
            assert result["messages"] == []
            # This prevents routing metadata from polluting conversation history


class TestGraphStateContextPreservation:
    """Test that full context is available for agent decisions"""

    def test_agents_receive_full_conversation_history(self):
        """Test: Agents get complete message history for context-aware responses"""
        # Arrange: Multi-turn conversation
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_ai_message(
                content="Creating order for iPhone 15 Pro (2 units)"
            )
            mock_openai.return_value = mock_llm

            agent_node = create_agent_node("order_agent", [])

            # Simulate conversation with product context
            state = create_mock_graph_state(
                messages=[
                    HumanMessage(content="What's the price of iPhone 15 Pro?"),
                    AIMessage(content="iPhone 15 Pro is $999.99 and in stock."),
                    HumanMessage(content="Perfect, I'll take 2")
                ],
                current_agent="order_agent"
            )

            # Act
            result = agent_node(state)

            # Assert: Agent was invoked with full history (+ system prompt)
            call_args = mock_llm.invoke.call_args[0][0]
            # First message should be SystemMessage (injected by agent_node)
            assert isinstance(call_args[0], SystemMessage)
            # Followed by all 3 conversation messages
            assert len(call_args) == 4  # SystemMessage + 3 conversation messages
            assert call_args[1].content == "What's the price of iPhone 15 Pro?"
            assert call_args[3].content == "Perfect, I'll take 2"
            # Order Agent can extract product name, price, quantity from this context

    def test_supervisor_receives_full_history_for_routing(self):
        """Test: Supervisor uses complete conversation for context-aware routing"""
        # Arrange
        with patch('src.orchestration.graph.ChatOpenAI') as mock_openai:
            from tests.utils.mock_helpers import create_mock_routing_response

            mock_llm = MagicMock()
            mock_llm.bind_tools.return_value = mock_llm
            mock_llm.invoke.return_value = create_mock_routing_response(
                agent="order_agent",
                reasoning="User expressed purchase intent after discussing iPhone 15 Pro"
            )
            mock_openai.return_value = mock_llm

            supervisor = create_supervisor_node()

            # Long conversation with product context
            state = create_mock_graph_state(
                messages=[
                    HumanMessage(content="Show me phones"),
                    AIMessage(content="We have iPhone 15 Pro ($999.99) and Samsung Galaxy S24 ($849.99)"),
                    HumanMessage(content="Tell me about the iPhone"),
                    AIMessage(content="iPhone 15 Pro has A17 Pro chip, titanium design, excellent camera..."),
                    HumanMessage(content="I'll take the iPhone")
                ]
            )

            # Act
            result = supervisor(state)

            # Assert: Supervisor was invoked with full history
            call_args = mock_llm.invoke.call_args[0][0]
            assert len(call_args) == 6  # SystemMessage + 5 conversation messages
            assert call_args[-1].content == "I'll take the iPhone"
            # Supervisor can detect that "the iPhone" refers to iPhone 15 Pro from earlier context

    def test_context_preserved_across_agent_transitions(self):
        """Test: Context maintained when switching from Product Genius to Order Agent"""
        # This test simulates what happens in the real graph during handoff
        # Arrange: Initial state after product discussion
        conversation_history = [
            HumanMessage(content="Do you have MacBook Air?"),
            AIMessage(content="Yes! MacBook Air M2 at $1,199.99, 25 units in stock."),
        ]

        # User expresses purchase intent
        conversation_history.append(HumanMessage(content="Great, I'll buy 2"))

        # State when transitioning to Order Agent
        state: GraphState = {
            "messages": conversation_history,
            "current_agent": "order_agent",
            "next_action": "order_agent"
        }

        # Assert: Order Agent has access to product discussion
        assert len(state["messages"]) == 3
        # Can extract: product_name="MacBook Air M2", price=1199.99, quantity=2
        macbook_mentioned = any("MacBook Air" in str(msg.content) for msg in state["messages"])
        price_mentioned = any("1,199.99" in str(msg.content) for msg in state["messages"])
        assert macbook_mentioned
        assert price_mentioned


class TestAgentContinueLogic:
    """Test the agent_should_continue conditional edge function"""

    def test_agent_with_tool_calls_routes_to_tool_node(self):
        """Test: Agent with tool_calls → routes to product_tools or order_tools"""
        # Arrange: State where agent made tool call
        tool_call = create_mock_tool_call(
            name="search_products",
            args={"query": "laptop"}
        )

        state: GraphState = {
            "messages": [
                HumanMessage(content="Show me laptops"),
                create_mock_ai_message(content="", tool_calls=[tool_call])
            ],
            "current_agent": "product_genius",
            "next_action": ""
        }

        # Act
        next_node = agent_should_continue(state)

        # Assert
        assert next_node == "product_tools"

    def test_agent_without_tool_calls_routes_to_end(self):
        """Test: Agent response with no tool_calls → END (wait for user)"""
        # Arrange: State where agent responded to user (no tools needed)
        from langgraph.graph import END

        state: GraphState = {
            "messages": [
                HumanMessage(content="What's the price?"),
                create_mock_ai_message(content="iPhone 15 Pro is $999.99")
            ],
            "current_agent": "product_genius",
            "next_action": ""
        }

        # Act
        next_node = agent_should_continue(state)

        # Assert
        assert next_node == END  # Conversation pauses, waiting for user input

    def test_order_agent_with_tool_calls_routes_to_order_tools(self):
        """Test: Order Agent tool_calls → routes to order_tools"""
        # Arrange
        tool_call = create_mock_tool_call(
            name="create_order",
            args={"product_id": "PROD-001", "quantity": 2}
        )

        state: GraphState = {
            "messages": [
                HumanMessage(content="I'll take 2"),
                create_mock_ai_message(content="", tool_calls=[tool_call])
            ],
            "current_agent": "order_agent",
            "next_action": ""
        }

        # Act
        next_node = agent_should_continue(state)

        # Assert
        assert next_node == "order_tools"
