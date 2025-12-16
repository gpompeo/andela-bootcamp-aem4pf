# Testing Documentation

Comprehensive testing infrastructure for the Dual-Agent E-Commerce Chatbot using a **hybrid approach**: pytest for deterministic code testing + LLM-as-judge for quality evaluation.

---

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Test Structure](#test-structure)
- [Pytest Tests](#pytest-tests)
- [LLM-as-Judge Scenario Tests](#llm-as-judge-scenario-tests)
- [Academic Criteria Mapping](#academic-criteria-mapping)
- [Interpreting Results](#interpreting-results)
- [Troubleshooting](#troubleshooting)

---

## Overview

### Why Hybrid Testing?

| Aspect       | Pytest (Unit/Integration) | Pytest (Scenarios) | Combined                           |
| ------------ | ------------------------- | ------------------ | ---------------------------------- |
| **Speed**    | <2 seconds                | ~30-60 seconds     | Fast feedback + Quality validation |
| **Cost**     | Free                      | ~$0.02 per run     | Minimal cost                       |
| **Coverage** | Code correctness          | LLM behavior       | Complete validation                |
| **Use Case** | Development (TDD)         | Pre-deployment     | Both                               |

**Strategy**: Use pytest unit/integration tests for fast iteration during development. Run scenario tests (with LLM-as-judge) before deployments or for academic demonstrations. All tests run through pytest for unified test execution.

---

## Quick Start

### Prerequisites

```bash
# 1. Install dependencies
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
uv pip install -e .  # Editable install

# 2. Configure environment
cp .env.example .env
# Add OPENAI_API_KEY=sk-proj-...
# (Optional) Add Langfuse credentials for trace logging

# 3. Initialize vector store (REQUIRED)
python scripts/initialize_vector_store.py
```

### Run All Tests

```bash
# Full suite (83 tests: unit + integration + scenarios)
bash scripts/run_all_tests.sh

# Fast feedback only (73 tests: unit + integration, <2 seconds)
bash scripts/run_all_tests.sh --pytest-only

# Scenario evaluation only (10 tests with LLM-as-judge, ~30-60 seconds)
bash scripts/run_all_tests.sh --eval-only
```

### Run Specific Test Suites

```bash
# Unit tests only (49 tests, <1 second)
pytest tests/unit/ -v

# Integration tests only (24 tests, ~1-2 seconds)
pytest tests/integration/ -v

# Scenario tests only (10 tests with LLM-as-judge, ~30-60 seconds)
pytest tests/scenarios/ -v -m llm_judge

# Single test file
pytest tests/unit/test_models.py -v

# Single test function
pytest tests/unit/test_models.py::TestOrderModelValidation::test_quantity_constraints -v
```

---

## Test Structure

```
tests/
├── conftest.py                           # Shared fixtures (mock LLM, temp DB, sample data)
├── unit/                                 # Unit tests (49 tests, <1s)
│   ├── test_models.py                    # Pydantic validation tests
│   └── test_database.py                  # CRUD operation tests
├── integration/                          # Integration tests (24 tests, ~1-2s)
│   ├── test_supervisor_routing.py        # Supervisor routing logic
│   └── test_graph_state.py               # LangGraph state management
├── scenarios/                            # Scenario tests (10 tests, ~30-60s)
│   └── test_critical_scenarios.py        # End-to-end scenarios with LLM-as-judge
└── utils/                                # Test utilities
    └── mock_helpers.py                   # Reusable mocking functions

evaluations/                              # LLM evaluation infrastructure
├── datasets/
│   ├── critical_scenarios.json           # 10 end-to-end test scenarios
│   ├── core_scenarios.json               # Additional scenario templates
│   └── rag_accuracy_queries.json         # 20 product search queries
├── judges/
│   └── scenario_judge.py                 # LLM-as-judge evaluator (used by pytest)
├── scorers/
│   ├── rag_accuracy_scorer.py            # LLM-as-judge for retrieval quality
│   ├── context_extraction_scorer.py      # Validates no re-asking behavior
│   └── simple_validators.py              # Deterministic validation helpers
└── experiments/
    ├── run_critical_eval.py              # Standalone evaluation script (alternative)
    └── test_scorers_basic.py             # Smoke tests for scorers
```

---

## Pytest Tests

### What Pytest Tests Cover

**Unit Tests (tests/unit/)**:

- ✅ **Pydantic Validation** (`test_models.py`)

  - OrderModel quantity constraints (1-100)
  - Total price validator (quantity × unit_price)
  - Email pattern validation
  - Product stock_status consistency
  - 49 edge cases total

- ✅ **Database CRUD** (`test_database.py`)
  - Create, read, update, delete operations
  - Persistence across sessions
  - Pagination and filtering
  - Duplicate prevention

**Integration Tests (tests/integration/)**:

- ✅ **Supervisor Routing** (`test_supervisor_routing.py`)

  - Product query → product_genius
  - Purchase with context → order_agent
  - Purchase without context → product_genius (asks clarification)
  - Goodbye → end
  - Question after goodbye → product_genius (restart)
  - 11 routing scenarios

- ✅ **LangGraph State** (`test_graph_state.py`)
  - Message accumulation (operator.add)
  - Context preservation across turns
  - Agent transitions
  - Tool call handling

### Key Features

1. **No API Calls**: All LLM responses mocked → free, fast, deterministic
2. **In-Memory Database**: Tests use `:memory:` SQLite → no cleanup needed
3. **Fixtures**: Reusable test data in `conftest.py`
4. **Parameterized Tests**: `@pytest.mark.parametrize` for edge cases

### Example Test Run

```bash
$ pytest tests/unit/ -v
============================= test session starts ==============================
collected 49 items

tests/unit/test_database.py::test_create_order PASSED                   [  2%]
tests/unit/test_database.py::test_get_order_by_id PASSED                [  4%]
...
tests/unit/test_models.py::test_quantity_constraints[0-True] PASSED     [ 38%]
tests/unit/test_models.py::test_quantity_constraints[101-True] PASSED   [ 44%]
...

============================== 49 passed in 0.11s ===============================
```

---

## LLM-as-Judge Scenario Tests

### What Scenario Tests Cover

The scenario tests (`tests/scenarios/test_critical_scenarios.py`) use an LLM-as-judge approach to evaluate end-to-end chatbot behavior across 10 critical scenarios:

- ✅ **RAG Retrieval Quality**

  - Semantic relevance (does retrieved product match query?)
  - Price accuracy (exact/close/wrong)
  - Hallucination detection (false info?)
  - Stock status accuracy

- ✅ **Context-Aware Extraction**

  - **CRITICAL**: No re-asking validation
  - Extracts product/quantity/price from conversation history
  - Tests autonomous handoff (Product Genius → Order Agent)
  - Multi-turn context preservation

- ✅ **Routing Correctness**
  - Supervisor routing decisions
  - Agent selection accuracy
  - Purchase intent detection
  - Order status and cancellation flows

### How It Works

1. **Test Data** (`evaluations/datasets/critical_scenarios.json`): JSON file with 10 test scenarios

   ```json
   {
     "id": "scenario_3_context_extraction",
     "conversation_history": [
       { "role": "user", "content": "Do you have MacBook Air in stock?" },
       {
         "role": "assistant",
         "content": "MacBook Air is in stock at $1,199.99..."
       }
     ],
     "input": "I'll take 2",
     "expected_output": {
       "agent": "order_agent",
       "should_create_order": true,
       "extracted_product": "MacBook Air",
       "extracted_quantity": 2,
       "no_reasking": true
     }
   }
   ```

2. **LLM Judge** (`evaluations/judges/scenario_judge.py`):

   - Takes conversation history, user input, actual chatbot response, and expected outcomes
   - Uses OpenAI API to evaluate response quality
   - Returns verdict with `is_pass` (boolean), `reasoning` (string), and `score` (float)

3. **Pytest Integration** (`tests/scenarios/test_critical_scenarios.py`):
   - Parameterized test that runs each scenario from the dataset
   - Invokes chatbot graph with conversation history
   - Calls LLM judge to evaluate the response
   - Creates Langfuse score (if configured)
   - Asserts pass/fail based on judge verdict

### Running Scenario Tests

```bash
# Via pytest (recommended - integrated with full test suite)
pytest tests/scenarios/ -v -m llm_judge

# Or via orchestration script (includes logging setup)
bash scripts/run_all_tests.sh --eval-only

# Alternative: Standalone evaluation script
python evaluations/experiments/run_critical_eval.py
```

**Expected Output**:

```
tests/scenarios/test_critical_scenarios.py::test_critical_scenario[scenario_1_product_price] PASSED
tests/scenarios/test_critical_scenarios.py::test_critical_scenario[scenario_2_multi_turn_context] PASSED
tests/scenarios/test_critical_scenarios.py::test_critical_scenario[scenario_3_context_extraction] PASSED
...
========================= 10 passed in 45.23s ==========================
```

### Cost Breakdown

- **10 scenarios**: ~20 LLM calls (chatbot + judge evaluations)
- **gpt-4o-mini**: ~$0.15 per 1M tokens
- **Total**: ~$0.02-0.05 per full run

**Langfuse Free Tier**: 50K events/month (optional for trace logging)

---

## Academic Criteria Mapping

### How Tests Map to Bootcamp Evaluation Criteria

| Criterion                  | Unit/Integration Tests   | Scenario Tests (LLM Judge)           | Test Files                                                 |
| -------------------------- | ------------------------ | ------------------------------------ | ---------------------------------------------------------- |
| **1.1 RAG Retrieval**      | Tool logic tests         | End-to-end product search validation | `test_models.py`, `test_critical_scenarios.py`             |
| **1.2 Order Agent**        | CRUD tests               | Real orders created in scenarios     | `test_database.py`, `test_critical_scenarios.py`           |
| **2.1 Function Calling**   | Tool validation          | Tool calls in scenario responses     | `test_models.py`, `test_critical_scenarios.py`             |
| **2.2 Autonomous Routing** | Routing logic tests      | Real routing decisions evaluated     | `test_supervisor_routing.py`, `test_critical_scenarios.py` |
| **3.1 Pydantic**           | 49 validation edge cases | Validation in scenario contexts      | `test_models.py`, `test_critical_scenarios.py`             |
| **3.2 Persistence**        | CRUD + restart tests     | Post-scenario DB verification        | `test_database.py`, `test_critical_scenarios.py`           |

### Demonstrating to Evaluators

1. **Run full test suite** (terminal):

   ```bash
   bash scripts/run_all_tests.sh
   # Shows 83 tests pass (73 fast + 10 scenario tests)
   ```

2. **Show pytest output** with detailed results:

   ```bash
   pytest tests/ -v
   # Unit tests: 49 passed in <1s
   # Integration tests: 24 passed in ~1s
   # Scenario tests: 10 passed in ~45s
   ```

3. **Show Langfuse dashboard** (browser, optional):

   - Go to [https://cloud.langfuse.com](https://cloud.langfuse.com)
   - Show traces with scores (scenario evaluations)
   - Show routing decisions and tool calls

4. **Query database** (terminal):

   ```bash
   sqlite3 data/orders.db "SELECT * FROM orders LIMIT 5;"
   # Shows orders created during scenario tests persisted
   ```

5. **Show this README** - Explains comprehensive testing methodology

---

## Interpreting Results

### Unit & Integration Test Results

**Success Criteria**:

- ✅ All 73 tests pass (49 unit + 24 integration)
- ✅ Execution time <2 seconds
- ✅ No deprecation errors (warnings OK)

**If tests fail**:

1. Check error message and traceback
2. Review test file (line numbers shown)
3. Verify fixtures are correct (check `conftest.py`)
4. Ensure vector store initialized (`python scripts/initialize_vector_store.py`)

### Scenario Test Results

**Success Criteria**:

- ✅ All 10 scenario tests pass
- ✅ Execution time ~30-60 seconds
- ✅ LLM judge provides passing verdicts with reasoning
- ✅ Traces visible in Langfuse dashboard (if configured)

**If scenario tests fail**:

1. Check test output for judge reasoning (shows why scenario failed)
2. Verify `OPENAI_API_KEY` is set correctly in `.env`
3. Check network connectivity for OpenAI API calls
4. Review failed scenario in `evaluations/datasets/critical_scenarios.json`
5. Check logs in `logs/scenario_*.log` for detailed output
6. Run individual scenario for debugging: `pytest tests/scenarios/test_critical_scenarios.py::test_critical_scenario[scenario_1_product_price] -v`

---

## Troubleshooting

### Common Issues

**Issue**: `ImportError: cannot import name 'get_settings' from 'src.config'`

- **Solution**: Run `uv pip install -e .` (editable install required)

**Issue**: `FileNotFoundError: vector_store not found`

- **Solution**: Run `python scripts/initialize_vector_store.py`

**Issue**: Unit/Integration tests hang or take >10 seconds

- **Solution**: Check for accidentally unmocked LLM calls. All OpenAI calls should be mocked in unit/integration tests.

**Issue**: Scenario tests fail with "No API key"

- **Solution**: Add `OPENAI_API_KEY=sk-proj-...` to `.env` file (required for LLM-as-judge evaluation)

**Issue**: Scenario tests pass but Langfuse dashboard shows no traces

- **Solution**: Langfuse credentials are optional. Add to `.env` for trace logging:
  ```bash
  LANGFUSE_PUBLIC_KEY=pk-lf-...
  LANGFUSE_SECRET_KEY=sk-lf-...
  LANGFUSE_BASE_URL=https://us.cloud.langfuse.com
  ```

**Issue**: Scenario tests fail with network errors

- **Solution**: Check internet connectivity. Scenario tests require OpenAI API access for LLM-as-judge evaluation.

**Issue**: `DeprecationWarning: datetime.datetime.utcnow()` warnings

- **Solution**: These are from Pydantic internals. Safe to ignore (not affecting test results).

### Getting Help

- **Pytest docs**: https://docs.pytest.org
- **Langfuse docs**: https://langfuse.com/docs

---

## Development Workflow

### Adding New Tests

1. **Unit test**: Add to `tests/unit/test_models.py` or `test_database.py`
2. **Integration test**: Add to `tests/integration/test_supervisor_routing.py` or `test_graph_state.py`
3. **Scenario test**: Add scenario to `evaluations/datasets/critical_scenarios.json` (auto-discovered by pytest)
4. **Use fixtures**: Import from `conftest.py` (e.g., `sample_products`, `temp_database`)
5. **Run tests**: `pytest tests/ -v` to verify

### Updating Evaluation Scenarios

1. **Edit dataset**: `evaluations/datasets/critical_scenarios.json`
2. **Add scenario**: Follow existing JSON structure with `id`, `conversation_history`, `input`, and `expected_output`
3. **Run tests**: `pytest tests/scenarios/ -v` (scenarios are auto-discovered)
4. **Check results**: Review pytest output for judge reasoning
5. **Optional**: Filter specific scenarios by editing `SCENARIOS_FILTER` in `tests/scenarios/test_critical_scenarios.py`

Example scenario structure:

```json
{
  "id": "scenario_new_test",
  "conversation_history": [],
  "input": "Your test query",
  "expected_output": {
    "agent": "product_genius",
    "should_use_tool": "search_products",
    "should_mention_price": true
  }
}
```

### CI/CD Integration (Future)

To add pytest to GitHub Actions:

```yaml
# .github/workflows/test.yml
name: Tests
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install -r requirements.txt
      - run: pip install -e .
      - run: python scripts/initialize_vector_store.py
      - run: pytest tests/ -v
```

**Note**: For CI, consider running only fast tests (`--pytest-only`) to avoid API costs. Run scenario tests manually before deployments.

---

## Summary

This testing infrastructure demonstrates:

- ✅ **Code Correctness**: 73 pytest tests (unit + integration) cover validation, CRUD, routing, state
- ✅ **LLM Quality**: 10 scenario tests with LLM-as-judge validate RAG accuracy, context awareness, routing
- ✅ **Academic Evidence**: Comprehensive proof for all bootcamp criteria (83 total tests)
- ✅ **Cost Effective**: ~$0.02-0.05 per full scenario evaluation run
- ✅ **Fast Feedback**: Unit/integration tests run in <2 seconds for TDD workflow
- ✅ **Unified Testing**: All tests run through pytest for consistent execution

**Best Practice**:

- Development: Use `bash scripts/run_all_tests.sh --pytest-only` for fast feedback (<2s)
- Pre-deployment: Run full suite `bash scripts/run_all_tests.sh` to include scenario tests (~60s)
- Debugging: Run specific test suites or individual tests with `pytest tests/<path>/ -v`

**Test Architecture**:

- **Fast deterministic tests** (73 tests): Validate code correctness without API calls
- **LLM-as-judge tests** (10 tests): Validate end-to-end behavior with real chatbot responses
- **Unified execution**: Single pytest framework for all test types
- **Optional observability**: Langfuse integration for trace logging and analysis
