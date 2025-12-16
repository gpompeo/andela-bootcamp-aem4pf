# Langfuse Scorer Usage Guide

This guide shows how to use the LLM-as-judge scorers for evaluating the dual-agent e-commerce chatbot.

## Overview

Two scorers have been created:

1. **RAG Accuracy Scorer** (`rag_accuracy_scorer.py`)
   - Evaluates product retrieval quality
   - Checks price accuracy and hallucination
   - Assesses semantic relevance of search results

2. **Context Extraction Scorer** (`context_extraction_scorer.py`)
   - Evaluates context extraction from conversation history
   - **CRITICAL**: Detects re-asking (Scenario 3 requirement)
   - Assesses multi-turn context retention

---

## Quick Start

### Basic RAG Scoring

```python
from langfuse import Langfuse
from evaluations.scorers.rag_accuracy_scorer import score_rag_retrieval

# Initialize Langfuse
langfuse = Langfuse()

# Score a chatbot response
scores = score_rag_retrieval(
    response="The iPhone 15 Pro Max costs $1199.99 and is in stock with 45 units available.",
    expected={
        "product_name": "iPhone 15 Pro Max",
        "approximate_price": 1199.99,
        "should_mention_price": True,
        "should_mention_stock": True
    },
    langfuse_client=langfuse,
    trace_id="trace_abc123"  # Optional: links scores to existing trace
)

print(scores)
# Output:
# {
#     "retrieval_precision": 1.0,
#     "price_accuracy": "exact",
#     "hallucination_check": True,
#     "reasoning": "Correct product retrieved with exact price match..."
# }
```

### Context Extraction Scoring (Critical for Scenario 3)

```python
from evaluations.scorers.context_extraction_scorer import score_context_extraction

# Score order creation with context extraction
scores = score_context_extraction(
    conversation=[
        {"role": "user", "content": "Do you have MacBook Air M2 in stock?"},
        {"role": "assistant", "content": "Yes, MacBook Air M2 is in stock at $1099.99."},
        {"role": "user", "content": "I'll take 2"}
    ],
    order_created={
        "product_name": "MacBook Air M2",
        "quantity": 2,
        "unit_price": 1099.99,
        "total_price": 2199.98
    },
    expected={
        "should_extract_product": "MacBook Air M2",
        "should_extract_quantity": 2,
        "should_extract_price": 1099.99,
        "should_not_reask_product": True  # CRITICAL requirement
    },
    langfuse_client=langfuse,
    trace_id="trace_xyz789"
)

print(scores)
# Output:
# {
#     "extraction_accuracy": 1.0,
#     "no_reasking": True,  # PASS: No re-asking detected
#     "context_awareness": "excellent",
#     "reasoning": "Perfect extraction from context...",
#     "reasking_evidence": []  # Empty = good
# }
```

---

## Integration with Datasets

### Scoring Against `critical_scenarios.json`

```python
import json
from langfuse import Langfuse
from evaluations.scorers import score_rag_retrieval, score_context_extraction

# Load dataset
with open("evaluations/datasets/critical_scenarios.json") as f:
    dataset = json.load(f)

langfuse = Langfuse()

# Example: Score Scenario 1 (Product Price Query)
scenario_1 = dataset["items"][0]  # id: "scenario_1_product_price"

# Assume you ran the chatbot and got this response
chatbot_response = "The iPhone 15 Pro Max is priced at $1199.99 and is currently in stock."

# Score it
scores = score_rag_retrieval(
    response=chatbot_response,
    expected=scenario_1["expected_output"],
    langfuse_client=langfuse
)

print(f"Scenario 1 Scores: {scores}")
```

### Scoring Scenario 3 (Complete Order Flow)

```python
# Scenario 3: CRITICAL test case
scenario_3 = dataset["items"][2]  # id: "scenario_3_complete_order_flow"

# Simulate chatbot execution
conversation_history = scenario_3["conversation_history"]
conversation_history.append({
    "role": "user",
    "content": scenario_3["input"]  # "I'll take 2"
})

# Assume order agent created this order
order_created = {
    "order_id": "ORD-abc123",
    "product_name": "MacBook Air M2",
    "quantity": 2,
    "unit_price": 1099.99,
    "total_price": 2199.98,
    "status": "pending"
}

# Score context extraction
scores = score_context_extraction(
    conversation=conversation_history,
    order_created=order_created,
    expected=scenario_3["expected_output"],
    langfuse_client=langfuse
)

# Check for CRITICAL failure
if not scores["no_reasking"]:
    print("CRITICAL FAILURE: Re-asking detected!")
    print(f"Evidence: {scores['reasking_evidence']}")
else:
    print("PASSED: No re-asking, context extracted correctly")
```

---

## Batch Scoring

### Score All RAG Test Cases

```python
from evaluations.scorers.rag_accuracy_scorer import batch_score_rag_accuracy

# Prepare test cases with responses
test_cases = [
    {
        "id": "scenario_1_product_price",
        "response": "The iPhone 15 Pro Max costs $1199.99...",
        "expected_output": {"product_name": "iPhone 15 Pro Max", "approximate_price": 1199.99}
    },
    {
        "id": "scenario_6_inventory_check",
        "response": "Yes, iPhone 15 Pro Max is in stock with 45 units.",
        "expected_output": {"expected_stock_status": "in_stock", "expected_quantity": 45}
    }
]

# Score in batch
results = batch_score_rag_accuracy(
    test_cases=test_cases,
    langfuse_client=langfuse,
    dataset_name="rag_evaluation_v1"
)

print(f"Average Retrieval Precision: {results['avg_retrieval_precision']:.2f}")
print(f"Hallucination Rate: {results['hallucination_rate']:.2%}")
print(f"Price Accuracy: {results['price_accuracy_breakdown']}")
```

### Score All Context Extraction Cases

```python
from evaluations.scorers.context_extraction_scorer import batch_score_context_extraction

test_cases = [
    {
        "id": "scenario_3_complete_order_flow",
        "conversation_history": [...],
        "order_created": {...},
        "expected_output": {...}
    }
]

results = batch_score_context_extraction(
    test_cases=test_cases,
    langfuse_client=langfuse,
    dataset_name="context_evaluation_v1"
)

print(f"No Re-asking Pass Rate: {results['no_reasking_pass_rate']:.2%}")
print(f"Context Awareness: {results['context_awareness_breakdown']}")
```

---

## Score Interpretation

### RAG Accuracy Scorer

| Score | Range/Values | Interpretation |
|-------|-------------|----------------|
| `retrieval_precision` | 0.0 - 1.0 | 1.0 = correct product, 0.5 = related, 0.0 = wrong |
| `price_accuracy` | exact/close/wrong/n/a | "exact" = within $0.01, "close" = within $10 |
| `hallucination_check` | True/False | True = clean, False = made-up info detected |
| `product_relevance` | 0.0 - 1.0 | Semantic match to user intent |

### Context Extraction Scorer

| Score | Range/Values | Interpretation |
|-------|-------------|----------------|
| `extraction_accuracy` | 0.0 - 1.0 | 1.0 = all fields correct, 0.0 = multiple errors |
| `no_reasking` | True/False | **CRITICAL**: False = FAIL for Scenario 3 |
| `context_awareness` | excellent/good/poor | "excellent" = perfect, "poor" = re-asked |
| `context_retention` | 0.0 - 1.0 | Multi-turn context maintenance |

---

## Re-asking Detection Patterns

The context scorer automatically detects these problematic patterns:

- "which product"
- "what product"
- "what would you like"
- "tell me the product"
- "please specify"
- "could you clarify which"
- "let me know which product"

**If any of these appear in agent responses → `no_reasking = False` → CRITICAL FAIL**

---

## Error Handling

Both scorers include graceful error handling:

```python
# If OpenAI API fails or JSON parsing errors occur:
# - Returns default conservative scores (0.0 for metrics, "wrong"/"poor" for categories)
# - Logs error details to console
# - Still logs to Langfuse with error comment
# - Never crashes the evaluation pipeline

try:
    scores = score_rag_retrieval(...)
except Exception as e:
    # Scorers catch internally, but you can still wrap for extra safety
    print(f"Scorer failed: {e}")
```

---

## Langfuse Integration

### Automatic Score Logging

All scores are automatically logged to Langfuse when `trace_id` is provided:

- **Numeric scores**: Logged as numeric type (0-1 range)
- **Categorical scores**: Logged as CATEGORICAL type (e.g., "excellent")
- **Boolean scores**: Logged as numeric (1.0 = True, 0.0 = False)
- **Comments**: Include reasoning and evidence

### Viewing in Langfuse UI

1. Navigate to your Langfuse project
2. Find traces by `trace_id` or `session_id`
3. Click on a trace to see all associated scores
4. Scores appear in the "Scores" tab with comments

### Linking to Observations

For tool-level scoring (more granular):

```python
scores = score_rag_retrieval(
    ...,
    trace_id="trace_123",
    observation_id="obs_search_products_456"  # Links to specific tool call
)
```

---

## Next Steps

1. **Run chatbot on test scenarios**: Execute all 10 scenarios from `critical_scenarios.json`
2. **Collect responses**: Save chatbot outputs with trace IDs
3. **Score with these tools**: Use batch scoring functions
4. **Analyze results**: Check aggregate statistics in Langfuse dashboard
5. **Iterate**: Fix issues highlighted by low scores

---

## Requirements

```bash
pip install langfuse langchain-openai
```

Environment variables:
```bash
OPENAI_API_KEY=sk-proj-...
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
```
