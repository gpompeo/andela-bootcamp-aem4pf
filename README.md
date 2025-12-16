# E-Commerce Chatbot with Multi-Agent Orchestration

**AI Bootcamp Capstone Project** - Intelligent e-commerce assistant featuring autonomous dual-agent orchestration with RAG-powered product search and context-aware order processing.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/🦜_LangChain-v0.3-green)](https://langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-v0.2-orange)](https://github.com/langchain-ai/langgraph)

---

## Project Description

This project implements a production-grade conversational e-commerce system featuring two autonomous agents orchestrated via LangGraph with OpenAI Function Calling. The system combines Retrieval-Augmented Generation (RAG) for product information with intelligent order processing, creating a seamless shopping experience from product discovery through checkout.

The **Product Genius Agent** leverages semantic search over a vector database of 84 products using Qdrant and OpenAI embeddings (text-embedding-3-small). It answers questions about prices, specifications, and availability with accuracy grounded in retrieved documents—eliminating hallucination and ensuring customers receive correct information every time. When customers ask "What's the price of iPhone 15 Pro?", the agent retrieves the exact product data and presents comprehensive details including price, stock status, and specifications.

The **Order Agent** takes over when purchase intent is detected through LLM analysis of conversation patterns. Instead of rigid keyword matching, the system autonomously recognizes natural language signals like "I'll take it", "buy 2", or "add to cart" and seamlessly transitions control. Critically, the Order Agent extracts all order details—product name, quantity, price, customer information—from the complete chat history without re-asking users for information already discussed. This context-aware extraction creates a friction-free checkout experience: a customer who just inquired about a MacBook's price can simply say "I'll take 2" and receive instant order confirmation.

All order data undergoes comprehensive validation using Pydantic models with Field constraints (quantity 1-100, price > 0) and custom validators (total price calculation verification, stock consistency checks). Orders persist to a SQLite database with unique order IDs, full CRUD operations, and verified survival across program restarts. The system implements proper error handling with user-friendly messages, graceful degradation when tools fail, and bidirectional handoff capability allowing customers to change their mind and return to product browsing.

Built with LangChain, LangGraph, Qdrant vector store, and Langfuse observability, this architecture demonstrates production-grade patterns for multi-agent systems: supervisor-based orchestration, autonomous tool selection via function calling, structured data validation, and comprehensive tracing for debugging and monitoring.

---

## Architecture

### System Flow Diagram

```
┌─────────────────┐
│   User Input    │ (CLI / Streamlit / FastAPI)
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────────────┐
│     LangGraph Supervisor                │
│  (Autonomous Intent-Based Routing)      │
└──────────┬──────────────────────────────┘
           │
    ┌──────┴───────┐
    │              │
    ▼              ▼
┌─────────────┐  ┌──────────────┐
│  Product    │  │  Order       │
│  Genius     │  │  Agent       │
│  Agent      │  │              │
│             │  │              │
│ Tools:      │  │ Tools:       │
│ • search    │  │ • create     │
│ • inventory │  │ • status     │
│ • overview  │  │ • cancel     │
│ • similar   │  │ • validate   │
└──────┬──────┘  └──────┬───────┘
       │                │
       ▼                ▼
┌──────────────┐  ┌──────────────┐
│  Qdrant      │  │  SQLite      │
│  Vector DB   │  │  Orders DB   │
│  (84 prods)  │  │  (CRUD ops)  │
└──────────────┘  └──────────────┘
```

### Agent Responsibilities

**Product Genius Agent**:

- **Tools**: `search_products`, `check_inventory`, `product_overview`, `find_similar_products`
- **Data Source**: Qdrant vector store with OpenAI embeddings (semantic search)
- **Role**: Answers product questions, provides recommendations, detects purchase intent
- **Handoff Trigger**: Recognizes phrases like "I'll buy", "place order", "I'll take X" via LLM analysis

**Order Agent**:

- **Tools**: `create_order`, `get_order_status`, `cancel_order`, `validate_order_details`
- **Data Destination**: SQLite database with Pydantic validation
- **Role**: Extracts order details from conversation history, validates data, persists orders
- **Context-Aware**: Retrieves product, quantity, price from chat without re-asking user

**Supervisor**:

- **Role**: Routes between agents based on conversation intent analysis
- **Mechanism**: OpenAI Function Calling with routing function (NOT keyword matching)
- **Bidirectional**: Allows returning from Order Agent to Product Genius if user changes mind

---

## Technical Decisions

### Why RAG for Product Information?

**Problem**: Traditional information query is not flexible and adaptive enough to handle a conversational interaction. Large Language Models (LLMs) alone tend to hallucinate product details when generating from memory. Asking "What's the price of iPhone 15 Pro?" might yield plausible but incorrect answers ($899, $1,049, $1,199) since the model lacks real-time inventory data and instead generates based on training data patterns.

**Solution**: Retrieval-Augmented Generation (RAG) grounds responses in actual product documents retrieved from a vector database. When users query prices, the system:

1. Embeds the query using OpenAI text-embedding-3-small (1536 dimensions)
2. Performs semantic similarity search against 84 indexed products in Qdrant
3. Retrieves top-k=5 most relevant product documents
4. Injects retrieved data into LLM context window
5. LLM generates response citing exact prices/specs from retrieved documents

This ensures 100% factual accuracy for prices and specifications while maintaining conversational flexibility. The semantic search handles natural language queries ("affordable laptops for students") better than keyword matching by understanding intent and context.

### Why Hybrid Search?

**Enhancement**: Combining semantic and keyword search for optimal product discovery.

The system uses **hybrid search** that merges two complementary approaches:

- **Dense vectors** (semantic search): OpenAI text-embedding-3-small (1536-dim) captures conceptual meaning and context. Handles queries like "laptop for programming" or "gift for tech enthusiast"
- **Sparse vectors** (keyword search): BM25 algorithm via fastembed provides exact keyword matching. Excels at precise product names like "iPhone 15 Pro Max" or SKU lookups
- **Fusion method**: Reciprocal Rank Fusion (RRF) intelligently combines results from both approaches, ensuring neither semantic nor exact matches are missed

**Benefits**: This dual approach handles both conceptual queries ("affordable laptop for students") AND exact product name searches ("MacBook Air M2") with high accuracy. The hybrid model reduces missed results while maintaining relevance ranking.

**Configuration** (`.env`):

```bash
SPARSE_MODEL=Qdrant/bm25                 # BM25 model for sparse vectors
HYBRID_FUSION_METHOD=rrf                 # Reciprocal Rank Fusion
HYBRID_RETRIEVAL_MULTIPLIER=3            # Retrieve k*3 candidates before fusion
```

---

### Why Function Calling?

**Problem**: Manual routing using keyword detection (`if "buy" in query: route_to_order_agent()`) is brittle and fails with natural language variations. Customers express purchase intent in countless ways: "I'll take it", "sign me up", "let's do it", "give me 2", "proceed to checkout"—rigid keyword matching misses most variations and creates poor user experience.

**Solution**: Function Calling allows the LLM to autonomously select tools based on conversation context and semantic understanding. Tools are defined with JSON schemas (name, description, parameters), and the LLM analyzes the full conversation history to determine:

- Which tool to call (search_products vs create_order vs get_order_status)
- What parameters to pass (product name from context, quantity from user statement)
- When to execute tools vs respond directly

The supervisor agent uses function calling with a routing function that returns `agent: "product_genius" | "order_agent" | "end"` along with reasoning. This creates truly autonomous orchestration—the LLM detects purchase intent from "Perfect, I'll get 2" even though it doesn't contain keywords "buy" or "order".

**Implementation**: Tools decorated with `@tool`, bound to LLM via `llm.bind_tools(tools)`, executed by ToolNode when `tool_calls` present in response. Supervisor settings (temperature 0.3 in case of GPT-4 family of models) configured to ensure consistent routing.

---

### Why Two Agents Instead of One?

**Problem**: A single agent handling both product search and order processing conflates information retrieval with transaction execution, leading to:

- Bloated system prompts (500+ lines trying to cover all scenarios)
- Confused context (mixing product research with order details)
- Difficult validation (where to apply Pydantic constraints?)
- Testing challenges (can't isolate product search from order logic)

**Solution**: Separation of concerns via specialized agents:

**Product Genius Agent**:

- **Specialization**: Read-only product information retrieval
- **Tools**: 4 search/information tools (no database writes)
- **Prompt**: Focused on product expertise, recommendation, intent detection (200 lines)
- **Responsibility**: Guide discovery, answer questions, signal purchase readiness

**Order Agent**:

- **Specialization**: Write-focused transaction processing
- **Tools**: 4 order management tools (create, read, update, delete)
- **Prompt**: Focused on order extraction, validation, confirmation (200 lines)
- **Responsibility**: Convert conversation to structured orders, persist data

This architecture enables:

- **Independent Testing**: Test product search without touching database
- **Clear Handoff**: Explicit transition when intent changes (browsing → purchasing)
- **Maintainability**: Each agent has ~200 line prompts vs single 500+ line prompt
- **Future Extensions**: Add new agents (Shipping, Support) without modifying existing ones

---

### How Agent Handoff Works

**Detection Mechanism**:
The supervisor agent analyzes conversation history using LLM reasoning (not regex/keywords):

1. **User**: "What's the price of iPhone 15 Pro?"
2. **Supervisor** analyzes: "This is a product information query" → Routes to Product Genius
3. **Product Genius**: "iPhone 15 Pro is $999.99 and in stock (45 units available)"
4. **User**: "Perfect, I'll take 2"
5. **Supervisor** analyzes: "User confirmed purchase with quantity after seeing product details" → Routes to Order Agent

**Context-Aware Extraction**:
The Order Agent receives the COMPLETE chat history and extracts order details without re-asking:

```python
# Order Agent analyzes history:
messages = [
    {"role": "user", "content": "What's the price of iPhone 15 Pro?"},
    {"role": "assistant", "content": "iPhone 15 Pro is $999.99..."},
    {"role": "user", "content": "I'll take 2"}
]

# Extracts:
# - product_name: "iPhone 15 Pro" (from assistant message)
# - product_id: "PROD-001" (from assistant message if mentioned)
# - quantity: 2 (from "I'll take 2")
# - unit_price: 999.99 (from assistant message)
# - total_price: 1999.98 (calculated)

create_order(
    product_id="PROD-001",
    product_name="iPhone 15 Pro",
    quantity=2,
    unit_price=999.99,
    total_price=1999.98
)
```

**Bidirectional Handoff**:
If user says "Actually, show me other laptops" during order creation, Order Agent detects intent change and returns control to Product Genius. Both agents can route back to supervisor for re-routing.

**LangGraph Implementation**:

- **Entry Point**: Supervisor node
- **Conditional Edges**: `should_continue()` checks for tool_calls or routing decisions
- **ToolNodes**: Automatic tool execution for each agent's tools
- **State Accumulation**: Messages list grows with `operator.add` preserving full context
- **Compiled Graph**: Pre-compiled workflow for efficient execution

---

## Features

### Product Catalog

**Release 1.0**: 84 products across 6 categories (expanded from initial 50-product pilot)

**Categories**:

- **Electronics**: Smartphones, laptops, tablets, and accessories
- **Clothing**: Apparel and fashion items
- **Home & Garden**: Furniture, decor, and outdoor equipment
- **Sports**: Athletic gear and equipment
- **Books**: Comprehensive collection across multiple genres with detailed metadata
- **Toys**: Games and entertainment products

### Core Features

- ✅ **Hybrid Product Search**: 84 products with embedding-based similarity search and keyword search and filter
- ✅ **Autonomous Agent Routing**: LLM-driven handoff with purchase intent detection
- ✅ **Context-Aware Ordering**: Extracts details from conversation without re-asking
- ✅ **Pydantic Validation**: Field constraints + custom validators for data integrity
- ✅ **Database Persistence**: SQLite with unique order IDs, CRUD operations
- ✅ **Multiple Interfaces**: CLI, Streamlit web UI, FastAPI REST API
- ✅ **Observability**: Langfuse integration for session tracking
- ✅ **Error Handling**: Graceful degradation with user-friendly messages

---

## Technology Stack

**LLM & Orchestration**:

- OpenAI API: defaults to `gpt-4o-mini` (chat), `text-embedding-3-small` (embeddings)
- LangChain: Tool integration and RAG patterns
- LangGraph: Multi-agent state machine orchestration

**Data & Storage**:

- Qdrant: Vector database (local mode with persistence and native support for hybrid search)
- SQLite: Order database with SQLAlchemy ORM
- Pydantic: Data validation and serialization

**Interfaces**:

- Streamlit: Web-based conversational UI
- FastAPI: RESTful API with auto-generated docs
- CLI: Command-line chat interface

**Observability**:

- Langfuse: Session tracking and trace management

**Development**:

- Python 3.12
- uv: Package management
- pytest: Testing framework

---

## Setup Instructions

### Prerequisites

- **Python**: 3.12 (recommend using `uv` or `pyenv`)
- **OpenAI API Key**: Required for LLM and embeddings
- **Langfuse Account**: Required for observability

## Production Deployment

⚠️ **Important**: This application is currently configured for development/demo use.

For production deployment, you MUST address:

- **CORS**: Currently allows all origins (wildcard `*`) - configure `ALLOWED_ORIGINS` environment variable with specific domains
- **Session Storage**: In-memory storage - sessions lost on restart. Migrate to Redis or database-backed sessions
- **Database**: SQLite not recommended for high concurrency - migrate to PostgreSQL for production
- **Security**: Implement API authentication, HTTPS, rate limiting, and secrets management

Among other complementary features.

---

### Installation

```bash
# Clone repository
git clone <repo-url>
cd andela-bootcamp-aem4pf

# Create virtual environment with uv (recommended)
uv venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Or use standard venv
python -m venv .venv
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
# Or: pip install -r requirements.txt

# Install project in editable mode (IMPORTANT)
uv pip install -e .
# Or: pip install -e .
```

### Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit .env and add your API keys
# Required:
OPENAI_API_KEY=sk-proj-your-key-here

# For observability (optional, code runs without):
LANGFUSE_PUBLIC_KEY=pk-lf-your-key-here
LANGFUSE_SECRET_KEY=sk-lf-your-key-here
LANGFUSE_BASE_URL=https://us.cloud.langfuse.com

# Configuration options:
DATABASE_PATH=./data/orders.db
QDRANT_PATH=./data/vector_store
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4o-mini
```

### Initialize Vector Store

**IMPORTANT**: Must be run before using the chatbot!

```bash
# First time setup (creates collection and indexes products)
python scripts/initialize_vector_store.py

# Force rebuild (if you modify products.json)
python scripts/initialize_vector_store.py --force
```

**Expected Output (First Run)**:

```
==============================================================
Initializing Qdrant Vector Store
==============================================================

[1/4] Creating VectorStoreManager...
✓ Manager created (collection: products)

[2/4] Initializing collection...
✓ Collection 'products' created

[3/4] Loading products from data/products.json...
✓ Loaded 84 products

[4/4] Generating embeddings and indexing products...
✓ Indexed 84 products successfully
```

**Expected Output (Subsequent Runs - Safe Mode)**:

```
==============================================================
Initializing Qdrant Vector Store
==============================================================

[1/4] Creating VectorStoreManager...
✓ Manager created (collection: products)

[2/4] Initializing collection...
ℹ️  Collection 'products' already exists. Skipping creation.
   Use force_recreate=True to rebuild the collection.
✓ Collection 'products' already exists
  Skipping re-indexing (use --force to rebuild)
```

The script automatically detects if the vector store is already initialized and skips re-indexing (saving time and API costs). Use `--force` only when you've modified product data.

---

## Usage

### Streamlit Web UI

Web-based conversational interface:

```bash
streamlit run app/streamlit_ui.py
```

Access at: `http://localhost:8501`

**Features**:

- Session management with user identification
- Real-time chat with message history
- Usage guide with example queries
- Session statistics

### FastAPI REST API

RESTful API server:

```bash
uvicorn src.api.main:app --reload --port 8000
```

**API Documentation**:

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

**Example API Usage**:

```bash
# Create session
curl -X POST http://localhost:8000/sessions \
  -H "Content-Type: application/json" \
  -d '{"user_id": "test_user"}'

# Response: {"session_id": "api-session-xxx", "user_id": "test_user", ...}

# Send message
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "api-session-xxx", "message": "Show me laptops"}'

# Get order
curl http://localhost:8000/orders/ORD-XXXXXXXXXXXX
```

### CLI Mode

Interactive command-line chat:

```bash
python src/chatbot.py
```

**Commands**:

- Type your message to chat
- `history` - View conversation history
- `clear` - Clear screen
- `quit` / `exit` - End session

---

## Database Schema

**Orders Table** (SQLite):

```sql
CREATE TABLE orders (
    order_id VARCHAR PRIMARY KEY,           -- Unique order ID (e.g., ORD-A1B2C3D4E5F6)
    product_id VARCHAR NOT NULL,            -- Product ID from catalog
    product_name VARCHAR NOT NULL,          -- Product name
    quantity INTEGER NOT NULL,              -- Order quantity (1-100)
    unit_price FLOAT NOT NULL,              -- Price per unit
    total_price FLOAT NOT NULL,             -- Total (quantity × unit_price)
    customer_name VARCHAR,                  -- Optional customer name
    customer_email VARCHAR,                 -- Optional customer email
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    status VARCHAR DEFAULT 'pending'        -- pending/confirmed/cancelled
);
```

**View Orders**:

```bash
sqlite3 orders.db "SELECT * FROM orders ORDER BY created_at DESC LIMIT 10;"
```

---

## Testing

This project implements a **hybrid testing approach** combining pytest (fast, deterministic code testing) with LLM-as-Judge evaluation (real LLM quality assessment) to provide comprehensive validation across all bootcamp evaluation criteria.

**Test Coverage**:

- ✅ 73 pytest tests (49 unit + 24 integration) - runs in <2 seconds
- ✅ 10 LLM-as-judge evaluation scenarios - validates real LLM behavior
- ✅ 100% academic criteria coverage (Pydantic, CRUD, RAG, routing, persistence)

### Quick Start

```bash
# Run all tests (pytest + LLM evaluation)
bash scripts/run_all_tests.sh

# Run pytest only (fast feedback, <2 seconds)
bash scripts/run_all_tests.sh --pytest-only

# Run LLM-as-judge evaluation only (~5 minutes, ~$0.05 cost)
bash scripts/run_all_tests.sh --eval-only
```

### Test Categories

**Pytest Tests** (Deterministic, Fast, Free):

- **Unit Tests** (`tests/unit/`):

  - Pydantic validation (quantity constraints, price validators, email patterns)
  - Database CRUD (create, read, update, delete, persistence)
  - 49 tests covering edge cases

- **Integration Tests** (`tests/integration/`):
  - Supervisor routing logic (11 routing scenarios)
  - LangGraph state management (message accumulation, context preservation)
  - 24 tests validating agent orchestration

**LLM-as-judge Evaluation** (Real LLM, Quality Metrics):

- RAG retrieval accuracy (semantic search correctness)
- Context-aware extraction (no re-asking validation)
- Routing correctness (purchase intent detection)
- 10 real conversations with scoring

### Run Specific Tests

```bash
# Unit tests only
pytest tests/unit/ -v

# Integration tests only
pytest tests/integration/ -v

# Specific test file
pytest tests/unit/test_models.py -v

# LLM-as-Judge evaluation
pytest test_critical_scenarios.py -v
```

### Manual Test Scenarios

For exploratory testing, comprehensive scenarios are documented in `evaluation/manual_test_scenarios.md`:

**Key Scenarios**:

1. Product Price Query (RAG accuracy)
2. Multi-Turn Context Maintenance
3. Complete Order Flow (purchase intent → order creation)
4. Ambiguous Query Handling
5. Invalid Order Validation (Pydantic)
6. Inventory Check
7. Similar Products Recommendation
8. Order Status Check
9. Order Cancellation
10. Bidirectional Agent Handoff

**Verify Results**:

```bash
# View orders created during testing
sqlite3 data/orders.db "SELECT order_id, product_name, quantity, total_price FROM orders ORDER BY created_at DESC LIMIT 10;"
```

### Documentation

For detailed testing documentation, architecture decisions, and troubleshooting:

- **Testing Guide**: `tests/README.md` - Complete testing documentation

---

## Project Structure

```
.
├── app/                              # Streamlit UI
│   └── streamlit_ui.py
├── data/                             # Product data
│   ├── products.json                 # 84 products
│   ├── orders.db                     # SQLite database
│   └── vector_store/                 # Qdrant persistence (generated)
├── evaluation                        # Support for LLM-as-judge testing and experiments
├── scripts/                          # Utility scripts
│   └── initialize_vector_store.py    # Vector store setup
│   └── run_all_tests.sh              # Automated testing script
├── src/                              # Main application
│   ├── agents/                       # Agent tools and prompts
│   │   ├── order_agent_tools.py      # 4 order tools
│   │   ├── product_genius_tools.py   # 4 product tools
│   │   └── prompts.py                # System prompts
│   ├── api/                          # FastAPI server
│   │   └── main.py                   # REST endpoints
│   ├── observability/                # Langfuse integration
│   │   └── langfuse_config.py
│   ├── orchestration/                # LangGraph state machine
│   │   └── graph.py                  # Multi-agent workflow
│   ├── chatbot.py                    # Main chatbot application
│   ├── config.py                     # Configuration management
│   ├── database.py                   # SQLite CRUD operations
│   ├── models.py                     # Pydantic models
│   └── vector_store.py               # Qdrant manager
├── tests/                            # Test suite
├── .env.example                      # Environment template
├── .gitignore
├── README.md                         # This file
└── requirements.txt                  # Python dependencies
```

---

## Development

### Adding New Products

Edit `data/products.json` and re-initialize vector store with `--force`:

```bash
# Force rebuild to re-index with updated products
python scripts/initialize_vector_store.py --force
```

Without `--force`, the script will skip re-indexing since the collection already exists.

### Adding New Tools

1. Define tool in `src/agents/<agent>_tools.py` using `@tool` decorator
2. Add to agent's tool list export
3. Update agent prompt in `src/agents/prompts.py`
4. Test with chatbot

### Debugging

**Enable Debug Output**:

- LangGraph routing decisions print to console: `[Supervisor] Routing to: ...`
- Langfuse traces available at: `https://us.cloud.langfuse.com`

**Common Issues**:

- Vector store not initialized → Run `python scripts/initialize_vector_store.py`
- Missing API key → Check `.env` file
- Import errors → Ensure all dependencies installed

---

## Changelog

### v1.0.0 (2025-12-16)

- Initial release
- Hybrid Product Search
- Autonomous Agent Routing and Context-Aware Ordering
- Pydantic Validation
- Order Database Persistence
- Interfaces: CLI, Streamlit web UI, FastAPI REST API
- Langfuse integration

---

## Acknowledgments

Built with:

- [LangChain](https://langchain.com/) - LLM application framework
- [LangGraph](https://github.com/langchain-ai/langgraph) - Multi-agent orchestration
- [OpenAI](https://openai.com/) - LLM and embeddings
- [Qdrant](https://qdrant.tech/) - Vector database
- [FastAPI](https://fastapi.tiangolo.com/) - Modern API framework
- [Streamlit](https://streamlit.io/) - Rapid UI development
