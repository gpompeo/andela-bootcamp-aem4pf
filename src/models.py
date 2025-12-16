from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import Optional, Literal, List
from datetime import datetime, UTC
from uuid import uuid4
from enum import Enum


class StockStatus(str, Enum):
    """Product stock availability status"""
    IN_STOCK = "in_stock"
    LOW_STOCK = "low_stock"
    OUT_OF_STOCK = "out_of_stock"


class ProductCategory(str, Enum):
    """Product category classification"""
    ELECTRONICS = "electronics"
    CLOTHING = "clothing"
    HOME_GARDEN = "home_garden"
    SPORTS = "sports"
    BOOKS = "books"
    TOYS = "toys"


class Product(BaseModel):
    """Product model matching products.json schema

    Used for validating product data loaded from JSON and retrieved from vector store.
    Ensures data integrity with field constraints and custom validators.
    """
    model_config = ConfigDict(use_enum_values=True)

    id: str = Field(..., min_length=1, description="Unique product identifier")
    name: str = Field(..., min_length=3, max_length=200, description="Product name")
    description: str = Field(..., min_length=10, description="Detailed product description")
    price: float = Field(..., gt=0, description="Product price in USD")
    stock_status: StockStatus = Field(..., description="Current stock availability")
    inventory_quantity: int = Field(..., ge=0, description="Quantity in stock")
    category: ProductCategory = Field(..., description="Product category")
    brand: Optional[str] = Field(None, min_length=1, description="Product brand")
    subcategory: Optional[str] = Field(None, description="Product subcategory (laptop, smartphone, etc.)")
    genre: Optional[str] = Field(None, description="Book genre (Science Fiction, Fantasy, etc.)")

    @field_validator('inventory_quantity')
    @classmethod
    def validate_stock_consistency(cls, v: int, info) -> int:
        """Ensure inventory_quantity matches stock_status

        Business Rules:
        - OUT_OF_STOCK products must have inventory_quantity = 0
        - IN_STOCK products must have inventory_quantity >= 10
        - LOW_STOCK products should have 1 <= inventory_quantity < 10
        """
        if 'stock_status' in info.data:
            status = info.data['stock_status']
            if status == StockStatus.OUT_OF_STOCK and v > 0:
                raise ValueError("OUT_OF_STOCK products must have inventory_quantity=0")
            if status == StockStatus.IN_STOCK and v < 10:
                raise ValueError("IN_STOCK products must have inventory_quantity>=10")
            if status == StockStatus.LOW_STOCK and (v == 0 or v >= 10):
                raise ValueError("LOW_STOCK products must have 1<=inventory_quantity<10")
        return v


class OrderModel(BaseModel):
    """Order model with comprehensive validation

    Validates all order details before database persistence. Ensures data integrity
    with field constraints and custom validators for business logic.
    """
    model_config = ConfigDict(use_enum_values=True)

    order_id: str = Field(
        default_factory=lambda: f"ORD-{uuid4().hex[:12].upper()}",
        description="Unique order identifier"
    )
    product_id: str = Field(..., min_length=1, description="Product ID from catalog")
    product_name: str = Field(..., min_length=1, description="Product name")
    quantity: int = Field(..., gt=0, le=100, description="Order quantity (1-100)")
    unit_price: float = Field(..., gt=0, description="Price per unit in USD")
    total_price: float = Field(..., gt=0, description="Total order price")
    customer_name: Optional[str] = Field(None, min_length=2, description="Customer name")
    customer_email: Optional[str] = Field(
        None,
        pattern=r'^[\w\.-]+@[\w\.-]+\.\w+$',
        description="Customer email address"
    )
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: Literal["pending", "confirmed", "cancelled"] = Field(default="pending")

    @field_validator('total_price')
    @classmethod
    def validate_total_price(cls, v: float, info) -> float:
        """Verify total_price = quantity × unit_price

        Ensures order total is calculated correctly with tolerance for floating point.
        """
        if 'quantity' in info.data and 'unit_price' in info.data:
            expected = round(info.data['quantity'] * info.data['unit_price'], 2)
            if abs(v - expected) > 0.01:
                raise ValueError(
                    f"Total price mismatch: expected ${expected:.2f}, got ${v:.2f}"
                )
        return v


class ChatMessage(BaseModel):
    """Chat message for conversation history management"""
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ConversationState(BaseModel):
    """LangGraph state for conversation management

    Tracks conversation flow, mentioned products, purchase intent, and session info.
    Used by LangGraph to maintain state across agent transitions.
    """
    messages: List[ChatMessage] = Field(default_factory=list)
    current_agent: Literal["product_genius", "order_agent", "supervisor"] = "supervisor"
    mentioned_products: List[str] = Field(default_factory=list)
    purchase_intent_detected: bool = False
    extracted_order_details: Optional[dict] = None
    session_id: str = Field(default_factory=lambda: f"session-{uuid4().hex[:8]}")
    user_id: Optional[str] = None
