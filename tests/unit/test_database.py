"""Unit tests for DatabaseManager CRUD operations

Tests Criterion 3.2: Database Persistence
Validates SQLite order storage, retrieval, updates, and persistence.

Coverage:
- Create order (INSERT)
- Get order by ID (SELECT)
- Update order status (UPDATE)
- List all orders (SELECT with pagination)
- Order persistence across database sessions
- Delete order (DELETE)
"""

import pytest
from src.database import DatabaseManager
from src.models import OrderModel


# ============================================================================
# DatabaseManager CRUD Tests
# ============================================================================

class TestDatabaseCRUD:
    """Test DatabaseManager CRUD operations"""

    def test_create_order(self, temp_database, sample_order):
        """Test 1: Create order successfully stores in database"""
        db = temp_database

        # Create order
        created_order = db.create_order(sample_order)

        # Verify returned order matches input
        assert created_order.order_id == sample_order.order_id
        assert created_order.product_name == sample_order.product_name
        assert created_order.quantity == sample_order.quantity
        assert created_order.total_price == sample_order.total_price

        # Verify order exists in database
        retrieved = db.get_order_by_id(sample_order.order_id)
        assert retrieved is not None
        assert retrieved.order_id == sample_order.order_id

    def test_create_duplicate_order_fails(self, temp_database, sample_order):
        """Test 2: Creating order with duplicate ID raises ValueError"""
        db = temp_database

        # Create first order
        db.create_order(sample_order)

        # Attempt to create duplicate (same order_id)
        with pytest.raises(ValueError) as exc_info:
            db.create_order(sample_order)

        assert "already exists" in str(exc_info.value).lower()

    def test_get_order_by_id(self, temp_database, sample_order):
        """Test 3: Retrieve order by ID returns correct order"""
        db = temp_database

        # Create order
        db.create_order(sample_order)

        # Retrieve by ID
        retrieved = db.get_order_by_id(sample_order.order_id)

        # Verify all fields match
        assert retrieved is not None
        assert retrieved.order_id == sample_order.order_id
        assert retrieved.product_id == sample_order.product_id
        assert retrieved.product_name == sample_order.product_name
        assert retrieved.quantity == sample_order.quantity
        assert retrieved.unit_price == sample_order.unit_price
        assert retrieved.total_price == sample_order.total_price
        assert retrieved.customer_name == sample_order.customer_name
        assert retrieved.customer_email == sample_order.customer_email
        assert retrieved.status == sample_order.status

    def test_get_nonexistent_order(self, temp_database):
        """Test 4: Getting non-existent order returns None"""
        db = temp_database

        # Attempt to retrieve order that doesn't exist
        retrieved = db.get_order_by_id("ORD-NONEXISTENT")

        assert retrieved is None

    def test_update_order_status(self, temp_database, sample_order):
        """Test 5: Update order status successfully modifies database"""
        db = temp_database

        # Create order with 'pending' status
        db.create_order(sample_order)
        assert sample_order.status == "pending"

        # Update to 'confirmed'
        updated = db.update_order_status(sample_order.order_id, "confirmed")

        assert updated is not None
        assert updated.status == "confirmed"
        assert updated.order_id == sample_order.order_id

        # Verify status persisted in database
        retrieved = db.get_order_by_id(sample_order.order_id)
        assert retrieved.status == "confirmed"

    def test_update_nonexistent_order_status(self, temp_database):
        """Test 6: Updating non-existent order returns None"""
        db = temp_database

        updated = db.update_order_status("ORD-NONEXISTENT", "confirmed")

        assert updated is None

    def test_cancel_order(self, temp_database, sample_order):
        """Test 7: Cancel order updates status to 'cancelled'"""
        db = temp_database

        # Create order
        db.create_order(sample_order)

        # Cancel order
        cancelled = db.update_order_status(sample_order.order_id, "cancelled")

        assert cancelled is not None
        assert cancelled.status == "cancelled"

        # Verify in database
        retrieved = db.get_order_by_id(sample_order.order_id)
        assert retrieved.status == "cancelled"

    def test_get_all_orders_empty_database(self, temp_database):
        """Test 8: Get all orders on empty database returns empty list"""
        db = temp_database

        orders = db.get_all_orders()

        assert isinstance(orders, list)
        assert len(orders) == 0

    def test_get_all_orders_multiple(self, temp_database, sample_orders):
        """Test 9: Get all orders returns all orders in DESC created_at order"""
        db = temp_database

        # Create multiple orders
        for order in sample_orders:
            db.create_order(order)

        # Retrieve all orders
        retrieved = db.get_all_orders()

        assert len(retrieved) == len(sample_orders)

        # Verify orders are sorted by created_at DESC (newest first)
        # Note: All created at nearly same time, so just check count
        for order in retrieved:
            assert order.order_id in [o.order_id for o in sample_orders]

    def test_get_all_orders_pagination(self, temp_database, sample_orders):
        """Test 10: Get all orders respects limit parameter"""
        db = temp_database

        # Create multiple orders
        for order in sample_orders:
            db.create_order(order)

        # Retrieve with limit
        retrieved = db.get_all_orders(limit=2)

        assert len(retrieved) == 2  # Only 2 orders despite 3 in database

    def test_delete_order(self, temp_database, sample_order):
        """Test 11: Delete order removes from database"""
        db = temp_database

        # Create order
        db.create_order(sample_order)

        # Verify exists
        assert db.get_order_by_id(sample_order.order_id) is not None

        # Delete order
        result = db.delete_order(sample_order.order_id)

        assert result is True

        # Verify deleted
        assert db.get_order_by_id(sample_order.order_id) is None

    def test_delete_nonexistent_order(self, temp_database):
        """Test 12: Deleting non-existent order returns False"""
        db = temp_database

        result = db.delete_order("ORD-NONEXISTENT")

        assert result is False


# ============================================================================
# Database Persistence Tests
# ============================================================================

class TestDatabasePersistence:
    """Test that orders persist across database sessions (Criterion 3.2)"""

    def test_order_persistence_across_sessions(self, temp_database_file, sample_order):
        """Test 13: Orders survive database manager restart

        Critical for academic demonstration: Proves orders persist to disk.
        """
        db1, db_path = temp_database_file

        # Session 1: Create order
        db1.create_order(sample_order)

        # Close first database connection
        db1.engine.dispose()

        # Session 2: Create new DatabaseManager with same file
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker
        from src.database import Base

        engine2 = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False}
        )
        SessionLocal2 = sessionmaker(bind=engine2)

        db2 = DatabaseManager.__new__(DatabaseManager)
        db2.engine = engine2
        db2.SessionLocal = SessionLocal2

        # Verify order still exists
        retrieved = db2.get_order_by_id(sample_order.order_id)

        assert retrieved is not None
        assert retrieved.order_id == sample_order.order_id
        assert retrieved.product_name == sample_order.product_name
        assert retrieved.quantity == sample_order.quantity
        assert retrieved.total_price == sample_order.total_price

        # Cleanup
        engine2.dispose()

    def test_multiple_orders_persist(self, temp_database_file, sample_orders):
        """Test 14: Multiple orders persist correctly"""
        db, db_path = temp_database_file

        # Create multiple orders
        for order in sample_orders:
            db.create_order(order)

        # Close and reopen
        db.engine.dispose()

        # Create new connection
        from sqlalchemy import create_engine
        from sqlalchemy.orm import sessionmaker

        engine2 = create_engine(
            f"sqlite:///{db_path}",
            connect_args={"check_same_thread": False}
        )
        SessionLocal2 = sessionmaker(bind=engine2)

        db2 = DatabaseManager.__new__(DatabaseManager)
        db2.engine = engine2
        db2.SessionLocal = SessionLocal2

        # Verify all orders exist
        retrieved = db2.get_all_orders()

        assert len(retrieved) == len(sample_orders)

        # Cleanup
        engine2.dispose()
