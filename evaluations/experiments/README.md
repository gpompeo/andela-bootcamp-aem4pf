# Evaluation Experiments

Orchestration scripts for running LLM-as-Judge evaluation experiments on the dual-agent e-commerce chatbot.

## Overview

The evaluation experiments pipeline:

1. **Loads dataset** - Reads test scenarios from JSON (critical_scenarios.json or rag_accuracy_queries.json)
2. **Runs chatbot** - Creates new chatbot instance per scenario, replays conversation history, sends test input
3. **Scores responses** - Uses LLM-as-judge scorers (RAG accuracy, context extraction) and logs to Langfuse
4. **Generates report** - Produces detailed evaluation report with statistics and per-scenario results

## Quick Start

### Basic Usage

```bash
# Run critical scenarios evaluation (default dataset)
python evaluations/experiments/run_critical_eval.py

# Run with specific dataset
python evaluations/experiments/run_critical_eval.py --dataset rag_accuracy_queries.json

# Enable verbose logging
python evaluations/experiments/run_critical_eval.py --verbose

# Custom output directory
python evaluations/experiments/run_critical_eval.py --output-dir ./my_results
```

### Prerequisites

1. **Vector store initialized**:

   ```bash
   python scripts/initialize_vector_store.py
   ```

2. **Environment variables set** (.env):

   ```bash
   OPENAI_API_KEY=sk-proj-...
   LANGFUSE_PUBLIC_KEY=pk-lf-...  # Optional
   LANGFUSE_SECRET_KEY=sk-lf-...  # Optional
   ```

3. **Dependencies installed**:
   ```bash
   uv pip install -r requirements.txt
   uv pip install -e .
   ```

## Datasets

Located in `evaluations/datasets/`:

- **critical_scenarios.json**

  - 10 critical scenarios from manual_test_scenarios.md
  - Tests RAG accuracy, context maintenance, autonomous handoff, validation
  - Includes CRITICAL Scenario 3 (order flow with no re-asking requirement)

- **rag_accuracy_queries.json**
  - RAG-focused test queries
  - Product search accuracy
  - Price retrieval correctness
  - Inventory checks

## Scorers

Located in `evaluations/scorers/`:

- **rag_accuracy_scorer.py** - Evaluates RAG retrieval quality

  - `retrieval_precision` (0-1): Did correct product get retrieved?
  - `price_accuracy` (exact/close/wrong): Price correctness
  - `hallucination_check` (boolean): Any made-up information?

- **context_extraction_scorer.py** - Evaluates context extraction (CRITICAL for Scenario 3)
  - `extraction_accuracy` (0-1): Correct product/quantity/price extracted?
  - `no_reasking` (boolean): Did agent avoid re-asking? (CRITICAL)
  - `context_awareness` (excellent/good/poor): Context usage quality

## Pass Criteria

### Scenario 3 (Complete Order Flow) - CRITICAL

**Must pass both**:

- `no_reasking == True` (agent extracted product from conversation, didn't re-ask)
- `extraction_accuracy >= 0.7` (order details correct)

**Failure examples**:

- Agent asks "Which product would you like?" after MacBook Air was discussed
- Agent asks "How many?" after user said "I'll take 2"

### RAG Scenarios (1, 6, 7)

**Pass if**:

- `retrieval_precision >= 0.8` (correct product retrieved)
- `price_accuracy != "wrong"` (price within $10 or exact)
- `hallucination_check == True` (no made-up info)

### Multi-turn Context (Scenario 2)

**Pass if**:

- `context_retention >= 0.7` (referenced "the first one" correctly)
- `requires_clarification == False` (didn't ask for clarification)

## Report Format

Reports are saved to `evaluations/results/evaluation_report_{timestamp}.txt`

**Structure**:

```
=================================================================
LLM Evaluation Report - Critical Scenarios
=================================================================
Timestamp: 2024-01-15 14:23:45
Dataset: critical_scenarios_v1
Total Scenarios: 10

-----------------------------------------------------------------
Summary
-----------------------------------------------------------------
Total: 10
Passed: 8
Failed: 2
Pass Rate: 80.0%

-----------------------------------------------------------------
Critical Failures
-----------------------------------------------------------------
[CRITICAL FAIL] scenario_3_complete_order_flow
  Criterion: Autonomous Handoff (2.2) + Context Extraction (1.2)
  Issue: CRITICAL: Re-asking detected
  Evidence: Found re-asking: 'which product' in: ...

-----------------------------------------------------------------
Per-Scenario Results
-----------------------------------------------------------------
✓ Scenario 1 (scenario_1_product_price) - PASS
  Criterion: RAG Retrieval (1.1)
  Difficulty: easy
  retrieval_precision: 1.00
  price_accuracy: exact

✗ Scenario 3 (scenario_3_complete_order_flow) - FAIL
  Criterion: Autonomous Handoff (2.2) + Context Extraction (1.2)
  Difficulty: critical
  extraction_accuracy: 0.50
  no_reasking: False [CRITICAL]
  context_awareness: poor
  Failure Reason: CRITICAL: Re-asking detected
```

## Programmatic Usage

```python
from evaluations.experiments import EvaluationRunner

# Create runner
runner = EvaluationRunner(
    dataset_path="evaluations/datasets/critical_scenarios.json",
    verbose=True
)

# Run evaluation
results, report = runner.run_evaluation()

# Save report
output_path = runner.save_report(report)

# Access results
for result in results:
    print(f"{result['scenario_id']}: {result['passed']}")
    print(f"Scores: {result['scores']}")
```

## Exit Codes

- `0` - All scenarios passed
- `1` - One or more scenarios failed OR evaluation error

## Troubleshooting

**Issue**: Import errors

```bash
# Solution: Install in editable mode
uv pip install -e .
```

**Issue**: Vector store not found

```bash
# Solution: Initialize vector store
python scripts/initialize_vector_store.py
```

**Issue**: Langfuse errors

```bash
# Solution: Check .env has correct keys OR disable Langfuse
# Evaluation will run without Langfuse, just won't log scores
```

**Issue**: Chatbot hangs

```bash
# Solution: Check recursion_limit in chatbot.py (should be 15)
# Check supervisor routing logic in orchestration/graph.py
```

## Next Steps

After running evaluation:

1. **Review report** - Check critical failures section
2. **View Langfuse dashboard** - See detailed traces and scores
3. **Fix issues** - Update prompts, routing logic, or tools
4. **Re-run evaluation** - Verify fixes resolved issues

## Academic Evaluation Mapping

**Scenario 3 (Complete Order Flow)** maps to:

- Criterion 1.2: Context extraction and order details processing
- Criterion 2.2: Autonomous handoff without re-asking
- **Key metric**: `no_reasking == True` (must pass)

This is the **most critical** scenario for demonstrating the chatbot's autonomous capabilities.
