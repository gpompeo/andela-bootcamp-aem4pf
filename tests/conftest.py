"""Pytest configuration and shared fixtures

Provides reusable fixtures for all test modules:
- Mock OpenAI LLM responses (no API calls)
- Temporary SQLite database (in-memory)
- Sample product data (5 test products)
- Sample order data

All fixtures use pytest's scope control for performance optimization.
"""

import pytest
import tempfile
import os
from unittest.mock import MagicMock, patch
from datetime import datetime
from typing import List

from src.models import OrderModel, Product, StockStatus, ProductCategory
from src.database import DatabaseManager, Base
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


# ============================================================================
# Mock LLM Fixtures
# ============================================================================

@pytest.fixture
def mock_openai_chat_response():
    """Mock AIMessage response from OpenAI"""
    from langchain_core.messages import AIMessage

    def _create_response(content: str, tool_calls=None):
        """Helper to create mock AI response"""
        return AIMessage(content=content, tool_calls=tool_calls or [])

    return _create_response


@pytest.fixture
def mock_chatmodel():
    """Mock ChatOpenAI model that returns configurable responses

    Usage:
        mock_llm = mock_chatmodel()
        mock_llm.invoke.return_value = AIMessage(content="Test response")
    """
    with patch('langchain_openai.ChatOpenAI') as mock:
        mock_instance = MagicMock()
        mock.return_value = mock_instance
        yield mock_instance


# ============================================================================
# Database Fixtures
# ============================================================================

@pytest.fixture
def temp_database():
    """Temporary in-memory SQLite database for testing

    Creates a fresh database for each test, automatically cleaned up.
    Uses in-memory SQLite (:memory:) for speed.

    Yields:
        DatabaseManager: Configured with temp database
    """
    # Create in-memory database
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    # Create DatabaseManager with mocked engine
    db = DatabaseManager.__new__(DatabaseManager)
    db.engine = engine
    db.SessionLocal = SessionLocal

    yield db

    # Cleanup (in-memory DB automatically cleared)
    engine.dispose()


@pytest.fixture
def temp_database_file():
    """Temporary file-based SQLite database for persistence testing

    Use this when testing that orders survive database restarts.

    Yields:
        tuple: (DatabaseManager, str) - Database manager and file path
    """
    # Create temporary database file
    fd, db_path = tempfile.mkstemp(suffix='.db')
    os.close(fd)

    # Create engine with temp file
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)

    # Create DatabaseManager
    db = DatabaseManager.__new__(DatabaseManager)
    db.engine = engine
    db.SessionLocal = SessionLocal

    yield db, db_path

    # Cleanup
    engine.dispose()
    if os.path.exists(db_path):
        os.remove(db_path)


# ============================================================================
# Product Fixtures
# ============================================================================

@pytest.fixture
def sample_products() -> List[Product]:
    """5 sample products for deterministic testing

    Covers different categories and stock statuses:
    - Electronics: iPhone 15 Pro (in stock)
    - Electronics: MacBook Air (in stock)
    - Electronics: Wireless Headphones (low stock)
    - Clothing: Running Shoes (in stock)
    - Home & Garden: Coffee Maker (out of stock)

    Returns:
        List[Product]: Validated Product instances
    """
    return [
        Product(
            id="PROD-TEST-001",
            name="iPhone 15 Pro",
            description="Latest iPhone with A17 Pro chip, titanium design, and advanced camera system",
            price=999.99,
            stock_status=StockStatus.IN_STOCK,
            inventory_quantity=50,
            category=ProductCategory.ELECTRONICS,
            brand="Apple"
        ),
        Product(
            id="PROD-TEST-002",
            name="MacBook Air M2",
            description="Thin and light laptop with M2 chip, 13-inch Retina display",
            price=1199.99,
            stock_status=StockStatus.IN_STOCK,
            inventory_quantity=25,
            category=ProductCategory.ELECTRONICS,
            brand="Apple"
        ),
        Product(
            id="PROD-TEST-003",
            name="Wireless Headphones",
            description="Premium noise-canceling wireless headphones with 30hr battery",
            price=249.99,
            stock_status=StockStatus.LOW_STOCK,
            inventory_quantity=5,
            category=ProductCategory.ELECTRONICS,
            brand="Sony"
        ),
        Product(
            id="PROD-TEST-004",
            name="Running Shoes",
            description="Lightweight running shoes with responsive cushioning",
            price=89.99,
            stock_status=StockStatus.IN_STOCK,
            inventory_quantity=100,
            category=ProductCategory.CLOTHING,
            brand="Nike"
        ),
        Product(
            id="PROD-TEST-005",
            name="Coffee Maker",
            description="Programmable coffee maker with thermal carafe and auto-brew",
            price=79.99,
            stock_status=StockStatus.OUT_OF_STOCK,
            inventory_quantity=0,
            category=ProductCategory.HOME_GARDEN,
            brand="Cuisinart"
        ),
    ]


@pytest.fixture
def sample_product(sample_products):
    """Single product for simple tests (iPhone 15 Pro)"""
    return sample_products[0]


# ============================================================================
# Order Fixtures
# ============================================================================

@pytest.fixture
def sample_order() -> OrderModel:
    """Valid order for testing

    Returns:
        OrderModel: iPhone 15 Pro order (qty: 2)
    """
    return OrderModel(
        product_id="PROD-TEST-001",
        product_name="iPhone 15 Pro",
        quantity=2,
        unit_price=999.99,
        total_price=1999.98,
        customer_name="Test User",
        customer_email="test@example.com",
        status="pending"
    )


@pytest.fixture
def sample_orders(sample_products) -> List[OrderModel]:
    """Multiple orders for list/pagination testing

    Returns:
        List[OrderModel]: 3 different orders
    """
    return [
        OrderModel(
            product_id="PROD-TEST-001",
            product_name="iPhone 15 Pro",
            quantity=1,
            unit_price=999.99,
            total_price=999.99,
            customer_name="Alice Johnson",
            customer_email="alice@example.com",
            status="pending"
        ),
        OrderModel(
            product_id="PROD-TEST-002",
            product_name="MacBook Air M2",
            quantity=2,
            unit_price=1199.99,
            total_price=2399.98,
            customer_name="Bob Smith",
            customer_email="bob@example.com",
            status="confirmed"
        ),
        OrderModel(
            product_id="PROD-TEST-003",
            product_name="Wireless Headphones",
            quantity=5,
            unit_price=249.99,
            total_price=1249.95,
            customer_name="Carol Davis",
            customer_email="carol@example.com",
            status="pending"
        ),
    ]


# ============================================================================
# Conversation Fixtures
# ============================================================================

@pytest.fixture
def sample_conversation_history():
    """Sample conversation with product context for testing handoff

    Simulates user asking about MacBook Air, then expressing purchase intent.
    Used for testing context-aware extraction.
    """
    from langchain_core.messages import HumanMessage, AIMessage

    return [
        HumanMessage(content="Do you have MacBook Air in stock?"),
        AIMessage(content="Yes! MacBook Air M2 is in stock at $1,199.99. We have 25 units available."),
        HumanMessage(content="What are the specs?"),
        AIMessage(content="MacBook Air M2 features: M2 chip, 13-inch Retina display, 8GB RAM, 256GB SSD..."),
    ]


# ============================================================================
# Configuration Fixtures
# ============================================================================

@pytest.fixture
def mock_settings():
    """Mock application settings for testing

    Prevents tests from using real .env values or accessing real databases.
    """
    with patch('src.config.get_settings') as mock:
        mock_settings_obj = MagicMock()
        mock_settings_obj.database_path = ":memory:"
        mock_settings_obj.qdrant_path = "./test_vector_store"
        mock_settings_obj.openai_api_key = "sk-test-fake-key"
        mock_settings_obj.chat_model = "gpt-4o-mini"
        mock_settings_obj.embedding_model = "text-embedding-3-small"
        mock.return_value = mock_settings_obj
        yield mock_settings_obj
