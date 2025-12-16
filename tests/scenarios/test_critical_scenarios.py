import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Dict, Generator

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy import text

from evaluations.judges.scenario_judge import evaluate_scenario
from src.database import DatabaseManager, OrderDB
from src.orchestration.graph import chatbot_graph
from src.observability.langfuse_config import get_langfuse_manager

# --- Test Configuration ---

SCENARIOS_FILE = Path(__file__).parent.parent.parent / "evaluations/datasets/critical_scenarios.json"

# Filter scenarios: Set to None to run all, or list specific IDs to run only those
# Example: ["scenario_1_rag_query", "scenario_3_context_extraction"]
SCENARIOS_FILTER: list[str] | None = None

# Load scenarios from the JSON file
def load_scenarios() -> list:
    """Loads scenarios and their IDs from the JSON file."""
    with open(SCENARIOS_FILE, "r") as f:
        data = json.load(f)
    scenarios = [(item["id"], item) for item in data["items"]]

    # Apply filter if specified
    if SCENARIOS_FILTER:
        scenarios = [(id, item) for id, item in scenarios if id in SCENARIOS_FILTER]

    return scenarios


# --- Fixtures ---

@pytest.fixture(scope="function")
def db_session() -> Generator[Any, Any, None]:
    """Yield a database session for a single test function and cleans up afterward."""
    db_manager = DatabaseManager()
    session = db_manager.get_session()
    try:
        yield session
    finally:
        # Teardown: Clean up database after test
        session.execute(text("DELETE FROM orders"))
        session.commit()
        session.close()


@pytest.fixture(scope="function")
def scenario_setup(request: Any, db_session: Any) -> None:
    """Handles scenario-specific setup by creating a mock order for relevant tests."""
    # This fixture inspects the parameters of the test that is running.
    # If the test is parameterized with 'scenario_id', it uses that ID to determine
    # if a mock order needs to be created in the database.
    if 'scenario_id' not in request.node.callspec.params:
        return  # Not a scenario test, or scenario_id is not a parameter

    scenario_id = request.node.callspec.params['scenario_id']

    if scenario_id in ["scenario_8_order_status_check", "scenario_9_order_cancellation"]:
        mock_orm_order = OrderDB(
            order_id="ORD-1A3145EEC0A5",
            product_id="PROD-MOCK-456",
            product_name="Mock Test Product",
            quantity=1,
            unit_price=123.45,
            total_price=123.45,
            status="pending"
        )
        db_session.add(mock_orm_order)
        db_session.commit()


# --- Main Test Function ---

@pytest.mark.llm_judge
@pytest.mark.parametrize(
    "scenario_id, scenario",
    load_scenarios(),
    ids=[item[0] for item in load_scenarios()]
)
def test_critical_scenario(scenario_id: str, scenario: Dict[str, Any], scenario_setup: None):
    """
    Runs a critical scenario and evaluates it using an LLM-as-Judge approach.
    This test is parameterized to run for each scenario defined in the JSON dataset.
    After each scenario, it explicitly flushes Langfuse traces.
    """
    # 1. Initialize the chatbot graph
    app = chatbot_graph

    # 2. Prepare the conversation history
    conversation_history: list[BaseMessage] = []
    for message in scenario.get("conversation_history", []):
        if message["role"] == "user":
            conversation_history.append(HumanMessage(content=message["content"]))
        elif message["role"] == "assistant":
            conversation_history.append(AIMessage(content=message["content"]))

    # 3. Run the scenario input through the graph
    # A unique session_id is created for each test run to ensure isolation in tracing.
    session_id = f"session_{datetime.now(UTC).strftime('%Y%m%d_%H%M%S')}"
    user_id = f"eval_{scenario_id}"
    config = {"configurable": {"session_id": session_id}}
    inputs = {"messages": conversation_history + [HumanMessage(content=scenario["input"])]}

    # Setup Langfuse callback handler for tracing (if enabled)
    langfuse_manager = get_langfuse_manager()
    callback_handler = None
    if langfuse_manager.enabled:
        callback_handler = langfuse_manager.get_callback_handler(
            trace_name=f"test_scenario_{scenario_id}",
            agent_name="test_runner",
            metadata={"scenario_id": scenario_id}
        )
        config["callbacks"] = [callback_handler]
        config["metadata"] = {
            "langfuse_session_id": session_id,
            "langfuse_user_id": user_id,
            "langfuse_tags": ["test", "scenario", scenario_id]
        }

    final_result = app.invoke(inputs, config)

    # 4. Use the LLM Judge to evaluate the outcome
    verdict = evaluate_scenario(
        conversation_history=scenario.get("conversation_history", []),
        user_input=scenario["input"],
        actual_response=final_result,
        expected_output=scenario["expected_output"],
    )

    # 5. Create Langfuse score from verdict
    if langfuse_manager.enabled and callback_handler is not None:
        trace_id = callback_handler.last_trace_id
        if trace_id:
            langfuse_manager.langfuse.create_score(
                trace_id=trace_id,
                name="scenario_evaluation",
                value=1.0 if verdict.get("is_pass", False) else 0.0,
                comment=verdict.get("reasoning", "No reasoning provided"),
                data_type="NUMERIC",
            )

    # 6. Assert the verdict from the judge
    assert verdict.get("is_pass", False), verdict.get("reasoning", "No reasoning provided by the judge.")

    # 7. Flush Langfuse traces
    # This ensures that all traces from this scenario run are sent to the Langfuse server
    # immediately, preventing data loss if the test suite is interrupted.
    if langfuse_manager.enabled:
        langfuse_manager.langfuse.flush()
        print(f"\n[Langfuse] Flushed traces for scenario: {scenario_id}")

