"""Streamlit UI for E-Commerce Chatbot

Provides web-based conversational interface with session management.

Usage:
    streamlit run app/streamlit_ui.py
"""

import streamlit as st
from datetime import datetime, UTC
from src.chatbot import EcommerceChatbot
import re


def sanitize_response(response: str) -> str:
    """Remove unwanted markdown code formatting from chatbot responses.

    Specifically handles cases where LLM wraps price information or
    numbers in backticks, which renders as green monospace code in Streamlit.

    Args:
        response: Raw chatbot response with potential formatting issues

    Returns:
        Cleaned response with backticks removed from inline code (preserves code blocks)
    """
    # Remove single backticks (inline code) but preserve triple backticks (code blocks)
    # Pattern: Match single backtick that's not followed by two more backticks
    cleaned = re.sub(r'`(?!``)', '', response)

    return cleaned


# Page configuration
st.set_page_config(
    page_title="E-Commerce Chatbot",
    page_icon="🛒",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better appearance
st.markdown("""
<style>
    /* Wider sidebar when expanded */
    section[data-testid="stSidebar"] {
        width: 350px !important;
    }
    section[data-testid="stSidebar"][aria-expanded="false"] {
        width: 80px !important;
    }
    section[data-testid="stSidebar"] > div {
        width: 350px !important;
    }
    section[data-testid="stSidebar"][aria-expanded="false"] > div {
        width: 80px !important;
    }

    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .session-info {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "chatbot" not in st.session_state:
    st.session_state.chatbot = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_id" not in st.session_state:
    st.session_state.user_id = None
if "input_key" not in st.session_state:
    st.session_state.input_key = 0

# Header
st.markdown('<div class="main-header">🛒 E-Commerce Chatbot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered Shopping Assistant with Multi-Agent Orchestration</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("Session Management")

    if st.session_state.user_id is None:
        # Session start form
        st.markdown("### Start New Session")
        user_input = st.text_input(
            "Enter your name:",
            key="user_name_input",
            placeholder="John Doe"
        )

        if st.button("Start Session", type="primary"):
            if user_input.strip():
                st.session_state.user_id = user_input.strip()
            else:
                timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
                st.session_state.user_id = f"anonymous_{timestamp}"

            st.session_state.chatbot = EcommerceChatbot(st.session_state.user_id)
            st.session_state.messages = []
            st.rerun()
    else:
        # Active session info
        st.success(f"**User:** {st.session_state.user_id}")
        st.info(f"**Session:** {st.session_state.chatbot.session_id}")

        if st.button("End Session", type="secondary"):
            st.session_state.chatbot.langfuse.end_session()
            st.session_state.chatbot = None
            st.session_state.messages = []
            st.session_state.user_id = None
            st.rerun()

    st.divider()

    # Usage guide
    st.markdown("### How to Use")
    st.markdown("""
**Product Search:**
- "Show me laptops"
- "What's the price of iPhone 15 Max?"
- "Do you have MacBook Air in stock?"
- "Show me books below $15"
- "What are your cheapest smartphones?"                                

**Product Details:**
- "Tell me more about [product]"
- "Find similar products to [product]"
- "Compare [product A] and [product B]"

**Place Order:**
- "I'll take it"
- "I want to buy 2"
- "Order [product]"

**Order Management:**
- "Check order ORD-XXX"
- "Cancel my order"
- "Order status"
    """)

    st.divider()

    # Statistics
    if st.session_state.chatbot:
        st.markdown("### Session Stats")
        message_count = len(st.session_state.messages)
        st.metric("Messages", message_count)

# Main chat interface
if st.session_state.chatbot is None:
    # Welcome message when no active session
    st.info("👈 Please start a session in the sidebar to begin chatting")

    st.markdown("---")
    st.markdown("### Features")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **Product Genius Agent**
        - Semantic product search
        - Inventory checking
        - Product recommendations
        - Price comparisons
        """)

    with col2:
        st.markdown("""
        **Order Agent**
        - Context-aware ordering
        - Order tracking
        - Order cancellation
        - Auto order extraction
        """)

else:
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            # Sanitize assistant messages in case they contain formatting issues
            content = message["content"]
            if message["role"] == "assistant":
                content = sanitize_response(content)
            st.markdown(content)

    # Chat input with unique key to handle special characters properly
    if prompt := st.chat_input(
        "Ask about products or place an order...",
        key=f"chat_input_{st.session_state.input_key}"
    ):
        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get chatbot response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.chatbot.chat(prompt)
                    # Sanitize response to remove unwanted formatting
                    cleaned_response = sanitize_response(response)
                    st.markdown(cleaned_response)
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    response = "I encountered an error. Please try again."
                    cleaned_response = response

        # Add assistant message to chat (store cleaned version)
        st.session_state.messages.append({"role": "assistant", "content": cleaned_response})
        # Increment key to force input widget refresh
        st.session_state.input_key += 1
        st.rerun()

# Footer
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #666; font-size: 0.9rem;">'
    'Powered by LangGraph, OpenAI, and Qdrant | Multi-Agent E-Commerce System'
    '</div>',
    unsafe_allow_html=True
)
