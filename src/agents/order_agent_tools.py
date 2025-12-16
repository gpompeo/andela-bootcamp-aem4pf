from typing import Annotated, Optional
from langchain_core.tools import tool
from src.database import DatabaseManager
from src.models import OrderModel
from pydantic import ValidationError
import threading

# Global database manager instance (thread-safe singleton)
_db_manager = None
_db_manager_lock = threading.Lock()

def get_db_manager() -> DatabaseManager:
    """Get or create global DatabaseManager instance (thread-safe)

    Uses double-check locking pattern to ensure thread safety
    while minimizing lock acquisition overhead.

    Returns:
        Singleton DatabaseManager instance
    """
    global _db_manager
    if _db_manager is None:
        with _db_manager_lock:
            if _db_manager is None:
                _db_manager = DatabaseManager()
    return _db_manager


@tool
def create_order(
    product_id: Annotated[str, "Product ID from the catalog (e.g., PROD-001)"],
    product_name: Annotated[str, "Name of the product being ordered"],
    quantity: Annotated[int, "Quantity to order (must be positive, max 100)"],
    unit_price: Annotated[float, "Price per unit in USD"],
    customer_name: Annotated[Optional[str], "Customer's name (if provided in conversation)"] = None,
    customer_email: Annotated[Optional[str], "Customer's email address (if provided)"] = None
) -> str:
    """Create a new order and persist it to the database.

    Validates all order details using Pydantic and returns order confirmation
    with unique order ID. Use this tool when the customer confirms their
    purchase intent.

    The LLM should extract:
    - product_id and product_name from the Product Genius's responses
    - quantity from user statements like "I'll take 2"
    - unit_price from the product information
    - customer details if mentioned in conversation
    """

    try:
        # Calculate total price
        total_price = round(quantity * unit_price, 2)

        # Create and validate order with Pydantic
        order = OrderModel(
            product_id=product_id,
            product_name=product_name,
            quantity=quantity,
            unit_price=unit_price,
            total_price=total_price,
            customer_name=customer_name,
            customer_email=customer_email
        )

        # Persist to database
        db_manager = get_db_manager()
        saved_order = db_manager.create_order(order)

        # Format success message
        confirmation = f"""✓ Order Created Successfully!

**Order ID:** {saved_order.order_id}
**Product:** {saved_order.product_name}
**Quantity:** {saved_order.quantity} unit(s)
**Unit Price:** ${saved_order.unit_price:.2f}
**Total:** ${saved_order.total_price:.2f}
**Status:** {saved_order.status}
"""

        if saved_order.customer_name:
            confirmation += f"**Customer:** {saved_order.customer_name}\n"
        if saved_order.customer_email:
            confirmation += f"**Email:** {saved_order.customer_email}\n"

        confirmation += f"\nYour order has been confirmed! Please save your order ID ({saved_order.order_id}) for tracking."

        return confirmation

    except ValidationError as e:
        # Handle Pydantic validation errors with user-friendly messages
        errors = []
        for error in e.errors():
            field = error['loc'][0] if error['loc'] else 'unknown'
            msg = error['msg']
            errors.append(f"  - {field}: {msg}")

        return "✗ Order validation failed:\n" + "\n".join(errors) + "\n\nPlease provide valid order details."

    except ValueError as e:
        # Handle business logic errors (e.g., duplicate order ID)
        return f"✗ Error creating order: {str(e)}"

    except Exception as e:
        # Catch-all for unexpected errors
        return f"✗ Unexpected error creating order: {str(e)}\n\nPlease try again or contact support."


@tool
def get_order_status(
    order_id: Annotated[str, "Order ID to look up (format: ORD-XXXXXXXXXXXX)"]
) -> str:
    """Retrieve the current status and details of an existing order.

    Returns comprehensive order information including product, quantity,
    price, status, and timestamp. Use this when customers ask to "check
    my order" or "what's the status of order X?"
    """

    db_manager = get_db_manager()
    order = db_manager.get_order_by_id(order_id)

    if not order:
        return f"✗ Order ID '{order_id}' not found. Please verify the order ID and try again."

    # Format order details
    details = f"""**Order Details**

**Order ID:** {order.order_id}
**Product:** {order.product_name}
**Quantity:** {order.quantity} unit(s)
**Unit Price:** ${order.unit_price:.2f}
**Total:** ${order.total_price:.2f}
**Status:** {order.status.upper()}
**Order Date:** {order.created_at.strftime('%Y-%m-%d %H:%M:%S')}
"""

    if order.customer_name:
        details += f"**Customer:** {order.customer_name}\n"
    if order.customer_email:
        details += f"**Email:** {order.customer_email}\n"

    return details


@tool
def cancel_order(
    order_id: Annotated[str, "Order ID to cancel (format: ORD-XXXXXXXXXXXX)"]
) -> str:
    """Cancel an existing order by updating its status to 'cancelled'.

    Use this when customers request to cancel their order. Returns
    confirmation of cancellation with order details.
    """

    db_manager = get_db_manager()

    # Check if order exists first
    order = db_manager.get_order_by_id(order_id)
    if not order:
        return f"✗ Order ID '{order_id}' not found. Cannot cancel a non-existent order."

    # Check if already cancelled
    if order.status == "cancelled":
        return f"ℹ Order {order_id} is already cancelled."

    # Update status to cancelled
    updated_order = db_manager.update_order_status(order_id, "cancelled")

    if updated_order:
        return f"""✓ Order {order_id} has been cancelled successfully.

**Product:** {updated_order.product_name}
**Quantity:** {updated_order.quantity} unit(s)
**Total:** ${updated_order.total_price:.2f}
**Status:** CANCELLED

Refund will be processed within 5-7 business days."""
    else:
        return f"✗ Failed to cancel order {order_id}. Please try again or contact support."


@tool
def validate_order_details(
    product_name: Annotated[str, "Product name to validate"],
    quantity: Annotated[int, "Quantity to validate (must be positive)"],
    price: Annotated[float, "Unit price to validate (must be positive)"]
) -> str:
    """Validate order details before creating the order.

    Checks if quantity and price are valid according to business rules.
    Use this tool to pre-validate before calling create_order to catch
    validation errors early and provide helpful feedback.
    """

    try:
        # Calculate total
        total_price = round(quantity * price, 2)

        # Use Pydantic validation with temporary product_id
        order = OrderModel(
            product_id="TEMP-VALIDATION",  # Temporary for validation
            product_name=product_name,
            quantity=quantity,
            unit_price=price,
            total_price=total_price
        )

        return f"""✓ Order details are valid!

**Product:** {product_name}
**Quantity:** {quantity} unit(s)
**Unit Price:** ${price:.2f}
**Total:** ${total_price:.2f}

Ready to confirm order. The customer can proceed with purchase."""

    except ValidationError as e:
        # Handle validation errors
        errors = []
        for error in e.errors():
            field = error['loc'][0] if error['loc'] else 'unknown'
            msg = error['msg']
            errors.append(f"  - {field}: {msg}")

        return "✗ Order validation failed:\n" + "\n".join(errors) + "\n\nPlease correct these issues before placing the order."


# Export tools list for LangGraph
ORDER_AGENT_TOOLS = [
    create_order,
    get_order_status,
    cancel_order,
    validate_order_details
]
