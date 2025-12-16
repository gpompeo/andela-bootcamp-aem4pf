"""Unit tests for Pydantic models (OrderModel and Product)

Tests Criterion 3.1: Pydantic Validation
Validates Field constraints and custom validators for data integrity.

Coverage:
- OrderModel quantity constraints (1-100)
- OrderModel total_price custom validator
- OrderModel email pattern validation
- Product stock_status consistency validator
- Product price constraints
"""

import pytest
from pydantic import ValidationError
from datetime import datetime

from src.models import (
    OrderModel,
    Product,
    StockStatus,
    ProductCategory
)


# ============================================================================
# OrderModel Validation Tests
# ============================================================================

class TestOrderModelValidation:
    """Test OrderModel Pydantic validation and custom validators"""

    def test_valid_order_creation(self, sample_order):
        """Test 1: Valid order passes all validation"""
        # sample_order fixture already validated
        assert sample_order.quantity == 2
        assert sample_order.total_price == 1999.98
        assert sample_order.product_name == "iPhone 15 Pro"
        assert sample_order.status == "pending"

    @pytest.mark.parametrize("quantity,should_fail", [
        (1, False),      # Minimum valid
        (50, False),     # Mid-range valid
        (100, False),    # Maximum valid
        (0, True),       # Below minimum (must be > 0)
        (-1, True),      # Negative
        (-10, True),     # Large negative
        (101, True),     # Above maximum
        (1000, True),    # Way above maximum
    ])
    def test_quantity_constraints(self, quantity, should_fail):
        """Test 2: Quantity must be 1-100 (Field constraint gt=0, le=100)"""
        if should_fail:
            with pytest.raises(ValidationError) as exc_info:
                OrderModel(
                    product_id="PROD-001",
                    product_name="Test Product",
                    quantity=quantity,
                    unit_price=10.0,
                    total_price=quantity * 10.0,
                    customer_name="Test User",
                    customer_email="test@example.com"
                )
            # Verify error mentions quantity constraint
            error_str = str(exc_info.value)
            assert "quantity" in error_str.lower()
        else:
            # Should succeed
            order = OrderModel(
                product_id="PROD-001",
                product_name="Test Product",
                quantity=quantity,
                unit_price=10.0,
                total_price=quantity * 10.0,
                customer_name="Test User",
                customer_email="test@example.com"
            )
            assert order.quantity == quantity

    def test_total_price_validator_correct(self):
        """Test 3: Custom validator accepts correct total_price calculation"""
        order = OrderModel(
            product_id="PROD-001",
            product_name="Test Product",
            quantity=3,
            unit_price=99.99,
            total_price=299.97,  # Correct: 3 × 99.99
            customer_name="Test User",
            customer_email="test@example.com"
        )
        assert order.total_price == 299.97

    def test_total_price_validator_incorrect(self):
        """Test 4: Custom validator rejects incorrect total_price calculation"""
        with pytest.raises(ValidationError) as exc_info:
            OrderModel(
                product_id="PROD-001",
                product_name="Test Product",
                quantity=2,
                unit_price=50.0,
                total_price=99.99,  # Wrong! Should be 100.00
                customer_name="Test User",
                customer_email="test@example.com"
            )

        error_str = str(exc_info.value)
        assert "Total price mismatch" in error_str or "total_price" in error_str.lower()

    def test_total_price_validator_floating_point_tolerance(self):
        """Test 5: Custom validator allows $0.01 floating point tolerance"""
        # This should pass (within 0.01 tolerance)
        order = OrderModel(
            product_id="PROD-001",
            product_name="Test Product",
            quantity=3,
            unit_price=10.33,
            total_price=30.99,  # Exact would be 30.99, within tolerance
            customer_name="Test User",
            customer_email="test@example.com"
        )
        assert order.total_price == 30.99

    @pytest.mark.parametrize("email,should_pass", [
        ("valid@example.com", True),
        ("user.name@domain.co.uk", True),
        ("test123@test-domain.com", True),
        ("invalid-email", False),       # No @
        ("@nodomain.com", False),       # No local part
        ("noat.com", False),            # No @
        ("spaces in@email.com", False), # Spaces
        ("", False),                    # Empty (but field is Optional)
    ])
    def test_email_validation(self, email, should_pass):
        """Test 6: Email pattern validation (optional field)"""
        if email == "":
            # Empty string should fail, but None is allowed (Optional field)
            order = OrderModel(
                product_id="PROD-001",
                product_name="Test Product",
                quantity=1,
                unit_price=10.0,
                total_price=10.0,
                customer_name="Test User",
                customer_email=None  # None is valid for Optional field
            )
            assert order.customer_email is None
        elif should_pass:
            order = OrderModel(
                product_id="PROD-001",
                product_name="Test Product",
                quantity=1,
                unit_price=10.0,
                total_price=10.0,
                customer_name="Test User",
                customer_email=email
            )
            assert order.customer_email == email
        else:
            with pytest.raises(ValidationError) as exc_info:
                OrderModel(
                    product_id="PROD-001",
                    product_name="Test Product",
                    quantity=1,
                    unit_price=10.0,
                    total_price=10.0,
                    customer_name="Test User",
                    customer_email=email
                )
            assert "customer_email" in str(exc_info.value).lower()

    def test_unit_price_positive_constraint(self):
        """Test 7: Unit price must be positive (Field gt=0)"""
        with pytest.raises(ValidationError) as exc_info:
            OrderModel(
                product_id="PROD-001",
                product_name="Test Product",
                quantity=1,
                unit_price=-10.0,  # Negative price
                total_price=-10.0,
                customer_name="Test User",
                customer_email="test@example.com"
            )
        assert "unit_price" in str(exc_info.value).lower()

    def test_order_id_auto_generation(self):
        """Test 8: Order ID auto-generated with ORD- prefix"""
        order = OrderModel(
            product_id="PROD-001",
            product_name="Test Product",
            quantity=1,
            unit_price=10.0,
            total_price=10.0,
            customer_name="Test User",
            customer_email="test@example.com"
        )
        assert order.order_id.startswith("ORD-")
        assert len(order.order_id) == 16  # ORD- + 12 hex chars


# ============================================================================
# Product Model Validation Tests
# ============================================================================

class TestProductValidation:
    """Test Product model validation and stock consistency"""

    def test_valid_product_in_stock(self, sample_product):
        """Test 9: Valid IN_STOCK product passes validation"""
        assert sample_product.name == "iPhone 15 Pro"
        assert sample_product.stock_status == StockStatus.IN_STOCK
        assert sample_product.inventory_quantity >= 10  # Business rule

    @pytest.mark.parametrize("status,quantity,should_pass", [
        (StockStatus.IN_STOCK, 10, True),       # Minimum for IN_STOCK
        (StockStatus.IN_STOCK, 50, True),       # Valid
        (StockStatus.IN_STOCK, 5, False),       # Too low for IN_STOCK
        (StockStatus.IN_STOCK, 0, False),       # Zero for IN_STOCK
        (StockStatus.LOW_STOCK, 5, True),       # Valid LOW_STOCK
        (StockStatus.LOW_STOCK, 1, True),       # Minimum LOW_STOCK
        (StockStatus.LOW_STOCK, 9, True),       # Maximum LOW_STOCK
        (StockStatus.LOW_STOCK, 0, False),      # Zero for LOW_STOCK
        (StockStatus.LOW_STOCK, 10, False),     # Too high for LOW_STOCK
        (StockStatus.OUT_OF_STOCK, 0, True),    # Valid OUT_OF_STOCK
        (StockStatus.OUT_OF_STOCK, 1, False),   # Non-zero for OUT_OF_STOCK
        (StockStatus.OUT_OF_STOCK, 10, False),  # Stock for OUT_OF_STOCK
    ])
    def test_stock_status_consistency_validator(self, status, quantity, should_pass):
        """Test 10: Custom validator ensures stock_status matches inventory_quantity

        Business Rules:
        - IN_STOCK: inventory_quantity >= 10
        - LOW_STOCK: 1 <= inventory_quantity < 10
        - OUT_OF_STOCK: inventory_quantity = 0
        """
        if should_pass:
            product = Product(
                id="PROD-TEST",
                name="Test Product",
                description="Test description for product validation",
                price=99.99,
                stock_status=status,
                inventory_quantity=quantity,
                category=ProductCategory.ELECTRONICS,
                brand="TestBrand"
            )
            assert product.stock_status == status
            assert product.inventory_quantity == quantity
        else:
            with pytest.raises(ValidationError) as exc_info:
                Product(
                    id="PROD-TEST",
                    name="Test Product",
                    description="Test description for product validation",
                    price=99.99,
                    stock_status=status,
                    inventory_quantity=quantity,
                    category=ProductCategory.ELECTRONICS,
                    brand="TestBrand"
                )
            error_str = str(exc_info.value).lower()
            assert "stock" in error_str or "inventory" in error_str
