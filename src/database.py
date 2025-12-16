from sqlalchemy import create_engine, Column, String, Float, Integer, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool
from typing import Optional, List
from datetime import datetime, UTC
from src.models import OrderModel
from src.config import get_settings

Base = declarative_base()


class OrderDB(Base):
    """SQLAlchemy ORM model for orders

    Maps to 'orders' table in SQLite database. Schema matches OrderModel Pydantic model
    for seamless conversion between database and application layers.
    """
    __tablename__ = "orders"

    order_id = Column(String, primary_key=True, index=True)
    product_id = Column(String, nullable=False)
    product_name = Column(String, nullable=False)
    quantity = Column(Integer, nullable=False)
    unit_price = Column(Float, nullable=False)
    total_price = Column(Float, nullable=False)
    customer_name = Column(String, nullable=True)
    customer_email = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.now(UTC))
    status = Column(String, default="pending")


class DatabaseManager:
    """Manages SQLite database operations for order persistence

    Provides CRUD operations with Pydantic validation. All operations use OrderModel
    for data validation before persistence, ensuring data integrity.
    """

    def __init__(self):
        settings = get_settings()
        # NOTE: SQLite with StaticPool ensures single connection for thread safety
        # For production with high concurrency, migrate to PostgreSQL with proper connection pooling
        self.engine = create_engine(
            f"sqlite:///{settings.database_path}",
            connect_args={"check_same_thread": False},  # Allow multi-threading
            poolclass=StaticPool  # Single connection pool for thread safety
        )
        # Create tables if they don't exist
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine)

    def get_session(self) -> Session:
        """Get database session for transactions"""
        return self.SessionLocal()

    def create_order(self, order: OrderModel) -> OrderModel:
        """Create new order with Pydantic validation

        Args:
            order: Validated OrderModel instance

        Returns:
            The created OrderModel

        Raises:
            ValueError: If order_id already exists

        Example:
            >>> order = OrderModel(
            ...     product_id="PROD-001",
            ...     product_name="iPhone 15 Pro",
            ...     quantity=2,
            ...     unit_price=999.99,
            ...     total_price=1999.98
            ... )
            >>> db.create_order(order)
        """
        session = self.get_session()
        try:
            # Convert Pydantic model to ORM model
            db_order = OrderDB(
                order_id=order.order_id,
                product_id=order.product_id,
                product_name=order.product_name,
                quantity=order.quantity,
                unit_price=order.unit_price,
                total_price=order.total_price,
                customer_name=order.customer_name,
                customer_email=order.customer_email,
                created_at=order.created_at,
                status=order.status
            )
            session.add(db_order)
            session.commit()
            session.refresh(db_order)
            return order
        except IntegrityError as e:
            session.rollback()
            raise ValueError(f"Order ID {order.order_id} already exists") from e
        finally:
            session.close()

    def get_order_by_id(self, order_id: str) -> Optional[OrderModel]:
        """Retrieve order by ID

        Args:
            order_id: Unique order identifier

        Returns:
            OrderModel if found, None otherwise
        """
        session = self.get_session()
        try:
            db_order = session.query(OrderDB).filter(
                OrderDB.order_id == order_id
            ).first()
            if db_order:
                return OrderModel(
                    order_id=db_order.order_id,
                    product_id=db_order.product_id,
                    product_name=db_order.product_name,
                    quantity=db_order.quantity,
                    unit_price=db_order.unit_price,
                    total_price=db_order.total_price,
                    customer_name=db_order.customer_name,
                    customer_email=db_order.customer_email,
                    created_at=db_order.created_at,
                    status=db_order.status
                )
            return None
        finally:
            session.close()

    def update_order_status(
        self, order_id: str, status: str
    ) -> Optional[OrderModel]:
        """Update order status (pending/confirmed/cancelled)

        Args:
            order_id: Order to update
            status: New status value

        Returns:
            Updated OrderModel if found, None otherwise
        """
        session = self.get_session()
        try:
            db_order = session.query(OrderDB).filter(
                OrderDB.order_id == order_id
            ).first()
            if db_order:
                db_order.status = status
                session.commit()
                session.refresh(db_order)
                return self.get_order_by_id(order_id)
            return None
        finally:
            session.close()

    def delete_order(self, order_id: str) -> bool:
        """Delete order by ID

        Args:
            order_id: Order to delete

        Returns:
            True if deleted, False if not found
        """
        session = self.get_session()
        try:
            db_order = session.query(OrderDB).filter(
                OrderDB.order_id == order_id
            ).first()
            if db_order:
                session.delete(db_order)
                session.commit()
                return True
            return False
        finally:
            session.close()

    def get_all_orders(self, limit: int = 100) -> List[OrderModel]:
        """Retrieve all orders with pagination

        Args:
            limit: Maximum number of orders to return (default: 100)

        Returns:
            List of OrderModel instances, ordered by created_at DESC
        """
        session = self.get_session()
        try:
            db_orders = session.query(OrderDB).order_by(
                OrderDB.created_at.desc()
            ).limit(limit).all()
            return [
                OrderModel(
                    order_id=o.order_id,
                    product_id=o.product_id,
                    product_name=o.product_name,
                    quantity=o.quantity,
                    unit_price=o.unit_price,
                    total_price=o.total_price,
                    customer_name=o.customer_name,
                    customer_email=o.customer_email,
                    created_at=o.created_at,
                    status=o.status
                )
                for o in db_orders
            ]
        finally:
            session.close()
