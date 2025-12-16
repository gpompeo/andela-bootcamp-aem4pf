"""LangGraph state machine for dual-agent e-commerce chatbot

Implements supervisor pattern with conditional routing between Product Genius
and Order Agent based on conversation context and purchase intent detection.
"""

from typing import Annotated, Literal, TypedDict
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
import operator

from src.config import get_settings
from src.agents.product_genius_tools import PRODUCT_GENIUS_TOOLS
from src.agents.order_agent_tools import ORDER_AGENT_TOOLS
from src.agents.prompts import get_agent_prompt
from src.utils.logger import setup_logger

# Setup logger for graph execution debugging
logger = setup_logger(__name__)


class GraphState(TypedDict):
    """LangGraph state for conversation flow

    Attributes:
        messages: Conversation history (accumulates with operator.add)
        current_agent: Currently active agent name
        next_action: Next routing decision from supervisor
    """
    messages: Annotated[list[BaseMessage], operator.add]
    current_agent: str
    next_action: str


def create_agent_node(agent_type: str, tools: list):
    """Create an agent node with tools bound to LLM

    Args:
        agent_type: Agent identifier ("product_genius" or "order_agent")
        tools: List of LangChain tools to bind to this agent

    Returns:
        Agent node function for LangGraph
    """
    settings = get_settings()

    # Create LLM with agent configuration (natural conversation)
    llm = ChatOpenAI(**settings.get_llm_params("agent"))

    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(tools)

    # Get agent-specific system prompt
    system_prompt = get_agent_prompt(agent_type)

    def agent_node(state: GraphState) -> dict:
        """Execute agent with system prompt and tools

        Args:
            state: Current graph state

        Returns:
            Updated state with agent response
        """
        # Inject system prompt at the beginning
        messages = [SystemMessage(content=system_prompt)] + state["messages"]

        # Invoke LLM with tools
        response = llm_with_tools.invoke(messages)

        # Return updated state
        return {
            "messages": [response],
            "current_agent": agent_type
        }

    return agent_node


def create_supervisor_node():
    """Create supervisor node for intelligent routing

    Returns:
        Supervisor node function that routes to appropriate agent
    """
    settings = get_settings()

    # Create LLM with supervisor configuration (lower temperature for consistent routing)
    llm = ChatOpenAI(**settings.get_llm_params("supervisor"))

    # Get supervisor system prompt
    system_prompt = get_agent_prompt("supervisor")

    # Define routing function for function calling
    routing_function = {
        "name": "route_to_agent",
        "description": "Route the conversation to the appropriate agent based on user intent",
        "parameters": {
            "type": "object",
            "properties": {
                "agent": {
                    "type": "string",
                    "enum": ["product_genius", "order_agent", "end"],
                    "description": "Which agent should handle this query or 'end' to conclude"
                },
                "reasoning": {
                    "type": "string",
                    "description": "Brief explanation of routing decision (for debugging)"
                }
            },
            "required": ["agent", "reasoning"]
        }
    }

    # Bind routing function as a tool with tool_choice to force its use
    llm_with_routing = llm.bind_tools(
        [routing_function],
        tool_choice={"type": "function", "function": {"name": "route_to_agent"}}
    )

    def supervisor_node(state: GraphState) -> dict:
        """Analyze conversation and route to appropriate agent

        Args:
            state: Current graph state

        Returns:
            Updated state with routing decision
        """
        # Inject supervisor system prompt
        messages = [SystemMessage(content=system_prompt)] + state["messages"]

        # Get routing decision from LLM
        response = llm_with_routing.invoke(messages)

        # Extract routing decision from tool calls
        if response.tool_calls:
            tool_call = response.tool_calls[0]
            agent_choice = tool_call["args"]["agent"]
            reasoning = tool_call["args"].get("reasoning", "")

            logger.debug(f"Supervisor routing to: {agent_choice} | Reason: {reasoning}")

            # Don't add supervisor's routing tool_calls to conversation history
            # These are meta-level routing decisions, not actual tool calls that need execution
            # Adding them would violate LangGraph's rule: "tool_calls must be followed by tool messages"
            return {
                "messages": [],  # Empty - don't pollute conversation with routing metadata
                "next_action": agent_choice
            }

        # Fallback: default to product genius for browsing
        logger.debug("No routing decision from supervisor, defaulting to product_genius")
        return {
            "messages": [],  # Empty - don't add routing messages to conversation
            "next_action": "product_genius"
        }

    return supervisor_node


def agent_should_continue(state: GraphState) -> str:
    """Determine next node for agent outputs (Product Genius / Order Agent)

    This is the conditional edge function that routes between nodes.

    Args:
        state: Current graph state

    Returns:
        Next node name or END
    """
    last_message = state["messages"][-1]
    current_agent = state.get("current_agent", "")

    logger.debug(f"Router - Agent: '{current_agent}', has tool_calls: {hasattr(last_message, 'tool_calls') and bool(last_message.tool_calls)}")

    # Check if last message has tool calls (agent wants to execute tools)
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        # Route to appropriate tool node
        if current_agent == "product_genius":
            logger.debug("Router → product_tools")
            return "product_tools"
        elif current_agent == "order_agent":
            logger.debug("Router → order_tools")
            return "order_tools"

    # No tool calls - agent has responded to user
    # End the graph execution and wait for next user message
    # This prevents supervisor from prematurely re-routing in the same turn
    # Example: Product Genius asks "Which product?" → END (wait for user answer)
    #          NOT: → Supervisor → Order Agent (causes premature handoff)
    logger.debug("Router → END (waiting for user input)")
    return END


def create_chatbot_graph():
    """Build and compile the LangGraph state machine

    Graph Structure:
        Entry → Supervisor (analyzes intent)
                ↓
        Product Genius Agent ⟷ Product Tools → END (wait for user)
                OR
        Order Agent ⟷ Order Tools → END (wait for user)

    Each user message triggers a fresh supervisor routing decision.
    Agents respond once per turn, then graph ends and waits for next user input.
    This prevents premature re-routing within a single conversational turn.

    Returns:
        Compiled LangGraph for conversation orchestration
    """
    # Create workflow with GraphState
    workflow = StateGraph(GraphState)

    # Add agent nodes
    workflow.add_node("supervisor", create_supervisor_node())
    workflow.add_node("product_genius", create_agent_node("product_genius", PRODUCT_GENIUS_TOOLS))
    workflow.add_node("order_agent", create_agent_node("order_agent", ORDER_AGENT_TOOLS))

    # Add tool execution nodes (ToolNode handles tool calling automatically)
    workflow.add_node("product_tools", ToolNode(PRODUCT_GENIUS_TOOLS))
    workflow.add_node("order_tools", ToolNode(ORDER_AGENT_TOOLS))

    # Set entry point: supervisor analyzes first message
    workflow.set_entry_point("supervisor")

    # Supervisor conditional routing (only checks next_action, not tool_calls)
    def supervisor_router(state: GraphState) -> str:
        """Route from supervisor based on next_action"""
        next_action = state.get("next_action", "product_genius")
        if next_action == "end":
            return END
        return next_action

    workflow.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "product_genius": "product_genius",
            "order_agent": "order_agent",
            END: END
        }
    )

    # Product Genius flow
    workflow.add_conditional_edges(
        "product_genius",
        agent_should_continue,
        {
            "product_tools": "product_tools",  # Execute tools
            END: END,                           # Agent responded to user, wait for input
        }
    )

    # Product tools always return to product genius
    workflow.add_edge("product_tools", "product_genius")

    # Order Agent flow
    workflow.add_conditional_edges(
        "order_agent",
        agent_should_continue,
        {
            "order_tools": "order_tools",      # Execute tools
            END: END,                           # Agent responded to user, wait for input
        }
    )

    # Order tools always return to order agent
    workflow.add_edge("order_tools", "order_agent")

    # Compile the graph
    return workflow.compile()


# Create and export the compiled graph
chatbot_graph = create_chatbot_graph()
