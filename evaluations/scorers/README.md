# LLM-as-Judge Scorers

LLM-as-judge scorers for evaluating the dual-agent e-commerce chatbot against academic criteria (Scenarios 1-10 from `manual_test_scenarios.md`).

## Overview

This package provides two specialized scorers that automatically evaluate chatbot performance using GPT-4o-mini as a judge:

### 1. RAG Accuracy Scorer (`rag_accuracy_scorer.py`)

**Purpose**: Evaluate RAG retrieval quality and product information accuracy

**Key Scores**:

- `retrieval_precision` (0-1): Did the correct product get retrieved?
- `price_accuracy` (categorical): Is the price exact/close/wrong?
- `hallucination_check` (boolean): Any fabricated information?
- `product_relevance` (0-1): Do search results match user intent?

**Use Cases**:

- Scenario 1: Product price queries
- Scenario 6: Inventory checks
- Scenario 7: Similar product recommendations
- Any RAG-powered product search evaluation

---

### 2. Context Extraction Scorer (`context_extraction_scorer.py`)

**Purpose**: Evaluate context awareness and the CRITICAL "no re-asking" requirement

**Key Scores**:

- `extraction_accuracy` (0-1): Correct product/quantity/price extracted?
- `no_reasking` (boolean): Did agent avoid re-asking for known info? **[CRITICAL]**
- `context_awareness` (categorical): excellent/good/poor
- `context_retention` (0-1): Multi-turn context maintenance

**Use Cases**:

- **Scenario 3: Complete order flow (CRITICAL TEST)**
- Scenario 2: Multi-turn context retention
- Scenario 10: Bidirectional handoff
- Any order creation from conversation context

---

## Installation

```bash
# Scorers are already in the project structure
# Ensure dependencies are installed:
pip install langfuse langchain-openai
```

**Environment Variables**:

```bash
# Required for scorers to work
OPENAI_API_KEY=sk-proj-...

# Optional (for Langfuse logging)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://us.cloud.langfuse.com
```

---

## Quick Start

### Score RAG Accuracy

```python
from langfuse import Langfuse
from evaluations.scorers import score_rag_retrieval

langfuse = Langfuse()

scores = score_rag_retrieval(
    response="The iPhone 15 Pro Max costs $1199.99 and is in stock.",
    expected={
        "product_name": "iPhone 15 Pro Max",
        "approximate_price": 1199.99,
        "should_mention_price": True
    },
    langfuse_client=langfuse,
    trace_id="trace_123"  # Optional
)

print(f"Retrieval Precision: {scores['retrieval_precision']}")
print(f"Price Accuracy: {scores['price_accuracy']}")
print(f"Hallucination Check: {scores['hallucination_check']}")
```

### Score Context Extraction (Scenario 3)

```python
from evaluations.scorers import score_context_extraction

scores = score_context_extraction(
    conversation=[
        {"role": "user", "content": "Show me MacBook Air M2"},
        {"role": "assistant", "content": "It's $1099.99 and in stock."},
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
        "should_not_reask_product": True
    },
    langfuse_client=langfuse
)

# Check CRITICAL requirement
if not scores["no_reasking"]:
    print("CRITICAL FAILURE: Re-asking detected!")
    print(scores["reasking_evidence"])
else:
    print("PASSED: Context extracted without re-asking")
```

---

## File Structure

```
evaluations/scorers/
├── __init__.py                        # Package exports
├── rag_accuracy_scorer.py            # RAG evaluation functions
├── context_extraction_scorer.py      # Context extraction functions
├── USAGE.md                          # Detailed usage guide
└── README.md                         # This file
```

---

## Key Features

### 1. LLM-as-Judge Architecture

Both scorers use GPT-4o-mini (temperature=0) to evaluate responses:

- **Consistency**: Temperature=0 ensures deterministic scoring
- **Transparency**: Includes detailed reasoning in every score
- **Flexibility**: Adapts to nuanced evaluation criteria

### 2. Automatic Langfuse Integration

When `trace_id` is provided, scores are automatically logged to Langfuse:

- Links scores to traces/observations
- Adds comments with reasoning
- Supports numeric, categorical, and boolean scores

### 3. Strict Re-asking Detection

The context scorer uses regex patterns to catch re-asking:

- Detects: "which product", "what would you like", "tell me the product", etc.
- Binary result: ANY re-asking = FAIL
- Provides evidence: Shows exact phrases that triggered detection

### 4. Graceful Error Handling

Both scorers handle failures gracefully:

- Returns default conservative scores (0.0 for metrics)
- Logs errors to console
- Never crashes evaluation pipeline
- Still attempts Langfuse logging with error comment

### 5. Batch Scoring Support

Process multiple test cases efficiently:

- `batch_score_rag_accuracy()`: Score multiple RAG queries
- `batch_score_context_extraction()`: Score multiple order flows
- Provides aggregate statistics (averages, pass rates, breakdowns)

---

## Scoring Rubric

### RAG Accuracy Scorer

| Metric                | Type        | Values                | Interpretation                                    |
| --------------------- | ----------- | --------------------- | ------------------------------------------------- |
| `retrieval_precision` | Numeric     | 0.0 - 1.0             | 1.0 = correct product, 0.5 = related, 0.0 = wrong |
| `price_accuracy`      | Categorical | exact/close/wrong/n/a | exact = ±$0.01, close = ±$10                      |
| `hallucination_check` | Boolean     | True/False            | True = clean, False = fabricated info             |
| `product_relevance`   | Numeric     | 0.0 - 1.0             | Semantic match to query intent                    |

### Context Extraction Scorer

| Metric                | Type        | Values              | Interpretation                                  |
| --------------------- | ----------- | ------------------- | ----------------------------------------------- |
| `extraction_accuracy` | Numeric     | 0.0 - 1.0           | 1.0 = all fields correct, 0.0 = multiple errors |
| `no_reasking`         | Boolean     | True/False          | **CRITICAL**: False = FAIL for Scenario 3       |
| `context_awareness`   | Categorical | excellent/good/poor | excellent = perfect, poor = re-asked            |
| `context_retention`   | Numeric     | 0.0 - 1.0           | Multi-turn context maintenance                  |

---

## Integration with Datasets

The scorers work seamlessly with datasets in `evaluations/datasets/`:

```python
import json
from evaluations.scorers import score_rag_retrieval

# Load dataset
with open("evaluations/datasets/critical_scenarios.json") as f:
    dataset = json.load(f)

# Score Scenario 1
scenario = dataset["items"][0]
chatbot_response = run_chatbot(scenario["input"])

scores = score_rag_retrieval(
    response=chatbot_response,
    expected=scenario["expected_output"],
    langfuse_client=langfuse
)
```

---

## Testing

Basic tests are available in `/tests/test_scorers_basic.py`:

```bash
# Run with pytest
pytest tests/test_scorers_basic.py -v

# Run standalone
python tests/test_scorers_basic.py
```

Tests cover:

- RAG accuracy scoring
- Context extraction scoring
- Re-asking pattern detection
- Product relevance evaluation

---

## Performance Notes

### API Calls

- Each `score_rag_retrieval()` call makes 1 OpenAI API request (LLM-as-judge)
- Each `score_context_extraction()` call makes 1 OpenAI API request
- Cost: ~$0.0001-0.0005 per score (using gpt-4o-mini)

### Latency

- Typical scoring latency: 1-3 seconds per score
- Batch scoring: Sequential (no parallel requests yet)
- For 10 scenarios: ~10-30 seconds total

### Caching

- No caching implemented yet
- Re-scoring same response will make new API call
- Consider implementing caching for large-scale evaluations

---

## Troubleshooting

### Error: "Missing OPENAI_API_KEY"

**Solution**: Set environment variable:

```bash
export OPENAI_API_KEY=sk-proj-...
```

### Error: "JSON parsing error"

**Cause**: LLM-as-judge returned non-JSON response

**Solution**: Scorers automatically handle this and return default scores. Check console output for raw response.

### Error: "Langfuse not available"

**Cause**: Langfuse not installed or credentials missing

**Solution**: This is non-fatal. Scores still compute, just won't log to Langfuse:

```bash
pip install langfuse
export LANGFUSE_PUBLIC_KEY=pk-lf-...
export LANGFUSE_SECRET_KEY=sk-lf-...
```

### Low Scores Despite Good Chatbot Response

**Cause**: LLM-as-judge might be too strict or expected values incorrect

**Solution**: Check `reasoning` field in scores for explanation. Adjust expected values in dataset if needed.

---

## Best Practices

### 1. Always Provide Trace IDs

Link scores to Langfuse traces for better traceability:

```python
scores = score_rag_retrieval(..., trace_id="trace_abc")
```

### 2. Use Batch Scoring for Efficiency

Process multiple cases together for better organization:

```python
results = batch_score_rag_accuracy(test_cases, langfuse)
```

### 3. Review Reasoning

Always check the `reasoning` field to understand score decisions:

```python
print(scores["reasoning"])
```

### 4. Monitor Re-asking Evidence

For context scoring, review evidence when `no_reasking` is False:

```python
if not scores["no_reasking"]:
    print("Re-asking detected:", scores["reasking_evidence"])
```

### 5. Keep Expected Values Updated

Sync dataset expected values with actual product data:

- Update prices if product data changes
- Verify stock quantities match current data
- Keep product names consistent

---

## Future Enhancements

Potential improvements for v2:

- [ ] Parallel batch scoring for faster evaluation
- [ ] Caching layer to avoid redundant API calls
- [ ] Custom scoring rubrics per scenario
- [ ] Weighted aggregate scores
- [ ] Confidence intervals for scores
- [ ] Support for alternative LLM judges (e.g., Claude)
- [ ] Automated threshold validation (pass/fail per scenario)

---

## Related Documentation

- **Detailed Usage**: See `USAGE.md` for comprehensive examples
- **Test Scenarios**: See `evaluations/manual_test_scenarios.md` for all 10 scenarios
- **Datasets**: See `evaluations/datasets/` for structured test cases
- **Langfuse Docs**: https://langfuse.com/docs/scores

---

## Support

For issues or questions:

1. Check `USAGE.md` for detailed examples
2. Run basic tests: `python tests/test_scorers_basic.py`
3. Review Langfuse traces for debugging
4. Check console output for error messages
