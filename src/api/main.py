"""FastAPI REST API for E-Commerce Chatbot

Provides RESTful endpoints for chat interactions and order management.

Usage:
    uvicorn src.api.main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime, UTC
import uuid

from src.chatbot import EcommerceChatbot
from src.database import DatabaseManager
from src.models import OrderModel
from src.config import get_settings


# FastAPI app configuration
app = FastAPI(
    title="E-Commerce Chatbot API",
    description="Multi-agent e-commerce chatbot with RAG and autonomous orchestration",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for web clients
# Security: Configure ALLOWED_ORIGINS in .env for production
# Default "*" allows all origins (development only)
# Production example: ALLOWED_ORIGINS=https://myapp.com,https://api.myapp.com
settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins.split(",") if settings.allowed_origins != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# WARNING: In-memory session storage - NOT PRODUCTION-READY
# Sessions are lost on server restart. For production deployments:
# - Use Redis for distributed session storage
# - Use database-backed sessions with persistence
# - Implement session expiration and cleanup
# See docs/PRODUCTION_DEPLOYMENT.md for migration guide
sessions = {}


# Request/Response Models
class SessionCreate(BaseModel):
    """Request to create new chat session"""
    user_id: Optional[str] = Field(None, description="Optional user identifier")


class SessionResponse(BaseModel):
    """Response with session information"""
    session_id: str = Field(..., description="Unique session identifier")
    user_id: str = Field(..., description="User identifier")
    created_at: datetime = Field(default_factory=datetime.now(UTC))


class ChatRequest(BaseModel):
    """Request to send chat message"""
    session_id: str = Field(..., description="Session identifier from POST /sessions")
    message: str = Field(..., min_length=1, description="User message")


class ChatResponse(BaseModel):
    """Response with chatbot reply"""
    session_id: str
    message: str = Field(..., description="User's message")
    response: str = Field(..., description="Chatbot's response")
    timestamp: datetime = Field(default_factory=datetime.now(UTC))


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    active_sessions: int
    timestamp: datetime = Field(default_factory=datetime.now(UTC))


# Endpoints

@app.get("/", tags=["root"])
def root():
    """Root endpoint with API information"""
    return {
        "name": "E-Commerce Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.post("/sessions", response_model=SessionResponse, tags=["sessions"])
def create_session(request: SessionCreate):
    """Create new chat session

    Creates a new chatbot instance with session tracking.

    Args:
        request: Session creation parameters

    Returns:
        Session information with unique session_id
    """
    session_id = f"api-session-{uuid.uuid4().hex[:12]}"
    user_id = request.user_id or "anonymous"

    # Create chatbot instance
    chatbot = EcommerceChatbot(user_id=user_id)

    # Store in sessions dict
    sessions[session_id] = {
        "chatbot": chatbot,
        "user_id": user_id,
        "created_at": datetime.now(UTC)
    }

    return SessionResponse(
        session_id=session_id,
        user_id=user_id,
        created_at=sessions[session_id]["created_at"]
    )


@app.delete("/sessions/{session_id}", tags=["sessions"])
def delete_session(session_id: str):
    """End and cleanup chat session

    Args:
        session_id: Session to terminate

    Returns:
        Success message

    Raises:
        HTTPException: If session not found
    """
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")

    # Cleanup
    sessions[session_id]["chatbot"].langfuse.end_session()
    del sessions[session_id]

    return {"message": "Session ended successfully", "session_id": session_id}


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
def chat(request: ChatRequest):
    """Send message to chatbot

    Processes user message and returns chatbot response.

    Args:
        request: Chat message with session_id

    Returns:
        Chatbot response

    Raises:
        HTTPException: If session not found or processing error
    """
    # Validate session exists
    if request.session_id not in sessions:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{request.session_id}' not found. Create session first via POST /sessions"
        )

    try:
        # Get chatbot from session
        chatbot = sessions[request.session_id]["chatbot"]

        # Process message
        response = chatbot.chat(request.message)

        return ChatResponse(
            session_id=request.session_id,
            message=request.message,
            response=response
        )

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing message: {str(e)}"
        )


@app.get("/orders/{order_id}", response_model=OrderModel, tags=["orders"])
def get_order(order_id: str):
    """Retrieve order by ID

    Args:
        order_id: Order identifier (e.g., ORD-XXXXXXXXXXXX)

    Returns:
        Order details

    Raises:
        HTTPException: If order not found
    """
    db = DatabaseManager()
    order = db.get_order_by_id(order_id)

    if not order:
        raise HTTPException(status_code=404, detail=f"Order '{order_id}' not found")

    return order


@app.get("/orders", response_model=List[OrderModel], tags=["orders"])
def list_orders(limit: int = 100):
    """List all orders with pagination

    Args:
        limit: Maximum number of orders to return (default: 100)

    Returns:
        List of orders ordered by created_at DESC
    """
    db = DatabaseManager()
    return db.get_all_orders(limit=limit)


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health_check():
    """Health check endpoint

    Returns:
        System health status and metrics
    """
    return HealthResponse(
        status="healthy",
        active_sessions=len(sessions)
    )


# Startup/Shutdown events
@app.on_event("startup")
async def startup_event():
    """Run on API startup"""
    print("="*60)
    print("E-Commerce Chatbot API - Starting")
    print("="*60)
    print("Docs: http://localhost:8000/docs")
    print("ReDoc: http://localhost:8000/redoc")
    print("="*60)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on API shutdown"""
    print("\nShutting down API - cleaning up sessions...")
    for session_id in list(sessions.keys()):
        sessions[session_id]["chatbot"].langfuse.end_session()
    print("Cleanup complete")
