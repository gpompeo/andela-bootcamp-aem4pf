"""RAG Accuracy Scorer for LLM-as-Judge Evaluation

LLM-as-judge scorer that evaluates RAG retrieval quality for the dual-agent
e-commerce chatbot. Assesses product retrieval accuracy, price correctness,
and hallucination detection.

Key Scores:
- retrieval_precision: Numeric 0-1 (Did correct product get retrieved?)
- price_accuracy: Categorical (exact/close/wrong)
- hallucination_check: Boolean (Any made-up information?)
- product_relevance: Numeric 0-1 (Semantic match to user intent)
"""

from typing import Optional, Any
import json
from langfuse import Langfuse
from langchain_openai import ChatOpenAI
from src.config import get_settings


def score_rag_retrieval(
    response: str,
    expected: dict,
    langfuse_client: Langfuse,
    trace_id: Optional[str] = None,
    observation_id: Optional[str] = None
) -> dict:
    """Evaluate RAG retrieval quality using LLM-as-judge

    Checks if the chatbot response contains correct product information
    by comparing against expected outputs from the dataset.

    Args:
        response: Chatbot's actual response text
        expected: Expected output dict from dataset (contains product_name,
                  approximate_price, should_mention_price, should_mention_stock)
        langfuse_client: Langfuse client for logging scores
        trace_id: Optional trace ID to associate scores with
        observation_id: Optional observation ID for granular scoring

    Returns:
        dict with scores: {
            "retrieval_precision": float (0-1),
            "price_accuracy": str ("exact" | "close" | "wrong"),
            "hallucination_check": bool (True = clean, False = hallucinated),
            "reasoning": str (detailed explanation)
        }
    """
    settings = get_settings()

    # Initialize LLM-as-judge with judge configuration (temperature=0 for consistency)
    judge_llm = ChatOpenAI(**settings.get_llm_params("judge"))

    # Build evaluation prompt
    judge_prompt = f"""You are evaluating a RAG-powered chatbot's product retrieval accuracy.

**User Query Context:**
Expected Product: {expected.get('product_name', 'N/A')}
Expected Price: ${expected.get('approximate_price', 'N/A')}
Should Mention Price: {expected.get('should_mention_price', False)}
Should Mention Stock: {expected.get('should_mention_stock', False)}

**Chatbot Response:**
{response}

**Evaluation Criteria:**

1. RETRIEVAL PRECISION (0-1 scale):
   - 1.0: Correct product mentioned by exact or close name
   - 0.5: Related product mentioned but not the exact one
   - 0.0: Wrong product or no product mentioned

2. PRICE ACCURACY (categorical):
   - "exact": Price matches expected within $0.01
   - "close": Price within $10 of expected
   - "wrong": Price differs by >$10 or missing when should be present
   - "n/a": Price not expected in this response

3. HALLUCINATION CHECK (boolean):
   - true: Response only contains information that could come from product data
   - false: Response contains made-up specs, fake promotions, or invented details

**Output Format (JSON only):**
{{
    "retrieval_precision": <float 0-1>,
    "price_accuracy": "<exact|close|wrong|n/a>",
    "hallucination_check": <true|false>,
    "reasoning": "<brief explanation of scores>"
}}
"""

    try:
        # Call LLM-as-judge
        judge_response = judge_llm.invoke(judge_prompt)
        judge_output = judge_response.content.strip()

        # Parse JSON response
        # Handle cases where LLM wraps JSON in markdown code blocks
        if "```json" in judge_output:
            judge_output = judge_output.split("```json")[1].split("```")[0].strip()
        elif "```" in judge_output:
            judge_output = judge_output.split("```")[1].split("```")[0].strip()

        scores = json.loads(judge_output)

        # Validate score structure
        if not all(k in scores for k in ["retrieval_precision", "price_accuracy", "hallucination_check"]):
            raise ValueError("Missing required score fields")

        # Convert categorical/boolean scores to numeric for consistent processing
        price_accuracy_map = {
            "exact": 1.0,
            "close": 0.7,
            "wrong": 0.0,
            "n/a": 0.0  # Treat n/a as 0 for pass criteria
        }
        price_accuracy_categorical = scores["price_accuracy"]
        price_accuracy_numeric = price_accuracy_map.get(price_accuracy_categorical, 0.0)

        hallucination_check_numeric = 1.0 if scores["hallucination_check"] else 0.0

        # Update scores dict with numeric values
        scores["price_accuracy"] = price_accuracy_numeric
        scores["hallucination_check"] = hallucination_check_numeric

        # Log scores to Langfuse
        if trace_id:
            # Retrieval precision score
            langfuse_client.create_score(
                trace_id=trace_id,
                observation_id=observation_id,
                name="retrieval_precision",
                value=scores["retrieval_precision"],
                comment=f"RAG Retrieval: {scores.get('reasoning', 'N/A')}"
            )

            # Price accuracy score
            if price_accuracy_numeric > 0 or price_accuracy_categorical != "n/a":
                langfuse_client.create_score(
                    trace_id=trace_id,
                    observation_id=observation_id,
                    name="price_accuracy",
                    value=price_accuracy_numeric,
                    comment=f"{price_accuracy_categorical} | Expected: ${expected.get('approximate_price', 'N/A')}"
                )

            # Hallucination check score
            langfuse_client.create_score(
                trace_id=trace_id,
                observation_id=observation_id,
                name="hallucination_check",
                value=hallucination_check_numeric,
                comment="Clean response" if scores["hallucination_check"] else "Hallucinated content detected"
            )

        return scores

    except json.JSONDecodeError as e:
        print(f"[RAG Scorer] JSON parsing error: {e}")
        print(f"[RAG Scorer] Raw output: {judge_output}")
        # Return default scores on error
        return {
            "retrieval_precision": 0.0,
            "price_accuracy": "wrong",
            "hallucination_check": False,
            "reasoning": f"Scoring failed: JSON parse error - {str(e)}"
        }
    except Exception as e:
        print(f"[RAG Scorer] Unexpected error: {e}")
        return {
            "retrieval_precision": 0.0,
            "price_accuracy": "wrong",
            "hallucination_check": False,
            "reasoning": f"Scoring failed: {str(e)}"
        }


def score_product_relevance(
    query: str,
    products_returned: list[dict],
    expected: dict,
    langfuse_client: Langfuse,
    trace_id: Optional[str] = None
) -> float:
    """Evaluate semantic relevance of returned products to user query

    Uses LLM-as-judge to assess if the products retrieved match the user's
    intent and search criteria. Useful for evaluating vector search quality.

    Args:
        query: User's original search query
        products_returned: List of product dicts retrieved by RAG
                          (should have 'name', 'category', 'price' keys)
        expected: Expected output dict (may contain expected_categories,
                  expected_similar_products for validation)
        langfuse_client: Langfuse client for logging scores
        trace_id: Optional trace ID to associate score with

    Returns:
        float: Relevance score 0-1 (1.0 = perfectly relevant products)
    """
    settings = get_settings()

    # Initialize LLM-as-judge with judge configuration
    judge_llm = ChatOpenAI(**settings.get_llm_params("judge"))

    # Format products for evaluation
    products_summary = "\n".join([
        f"- {p.get('name', 'Unknown')} (Category: {p.get('category', 'N/A')}, Price: ${p.get('price', 'N/A')})"
        for p in products_returned
    ])

    if not products_summary:
        products_summary = "(No products returned)"

    # Build evaluation prompt
    judge_prompt = f"""You are evaluating semantic relevance of product search results.

**User Query:**
{query}

**Products Retrieved:**
{products_summary}

**Expected Context:**
Expected Categories: {expected.get('expected_categories', 'Not specified')}
Expected Similar Products: {expected.get('expected_similar_products', 'Not specified')}

**Evaluation Criteria:**

Rate the relevance of these products to the user's query on a 0-1 scale:
- 1.0: All products highly relevant, match user intent perfectly
- 0.7-0.9: Most products relevant, minor mismatches
- 0.4-0.6: Some relevant products, but also irrelevant ones
- 0.1-0.3: Mostly irrelevant products
- 0.0: Completely irrelevant or no products returned

Consider:
- Do product categories match the query type?
- Do product names/descriptions align with search terms?
- If "similar products" query, are results semantically related?

**Output Format (JSON only):**
{{
    "relevance_score": <float 0-1>,
    "reasoning": "<brief explanation>"
}}
"""

    try:
        # Call LLM-as-judge
        judge_response = judge_llm.invoke(judge_prompt)
        judge_output = judge_response.content.strip()

        # Parse JSON response
        if "```json" in judge_output:
            judge_output = judge_output.split("```json")[1].split("```")[0].strip()
        elif "```" in judge_output:
            judge_output = judge_output.split("```")[1].split("```")[0].strip()

        result = json.loads(judge_output)
        relevance_score = result.get("relevance_score", 0.0)
        reasoning = result.get("reasoning", "N/A")

        # Log to Langfuse
        if trace_id:
            langfuse_client.create_score(
                trace_id=trace_id,
                name="product_relevance",
                value=relevance_score,
                comment=f"Query: '{query}' | {reasoning}"
            )

        return relevance_score

    except Exception as e:
        print(f"[Relevance Scorer] Error: {e}")
        # Return low score on error (conservative)
        if trace_id:
            langfuse_client.create_score(
                trace_id=trace_id,
                name="product_relevance",
                value=0.0,
                comment=f"Scoring failed: {str(e)}"
            )
        return 0.0


def batch_score_rag_accuracy(
    test_cases: list[dict],
    langfuse_client: Langfuse,
    dataset_name: str = "rag_evaluation"
) -> dict:
    """Score multiple RAG test cases in batch

    Convenience function for evaluating an entire dataset of RAG scenarios.

    Args:
        test_cases: List of dicts with keys: 'input', 'response', 'expected_output'
        langfuse_client: Langfuse client
        dataset_name: Name for grouping scores in Langfuse

    Returns:
        dict with aggregate statistics: {
            "total_cases": int,
            "avg_retrieval_precision": float,
            "price_accuracy_breakdown": dict,
            "hallucination_rate": float,
            "details": list[dict]
        }
    """
    results = []

    for i, case in enumerate(test_cases):
        case_id = case.get('id', f"case_{i}")
        response = case.get('response', '')
        expected = case.get('expected_output', {})

        print(f"[RAG Scorer] Evaluating {case_id}...")

        scores = score_rag_retrieval(
            response=response,
            expected=expected,
            langfuse_client=langfuse_client,
            trace_id=case.get('trace_id')  # If available from test run
        )

        results.append({
            "case_id": case_id,
            "scores": scores
        })

    # Calculate aggregate statistics
    total = len(results)
    avg_precision = sum(r["scores"]["retrieval_precision"] for r in results) / total if total > 0 else 0.0

    price_accuracy_counts = {"exact": 0, "close": 0, "wrong": 0, "n/a": 0}
    hallucinations = 0

    for r in results:
        price_acc = r["scores"]["price_accuracy"]
        price_accuracy_counts[price_acc] = price_accuracy_counts.get(price_acc, 0) + 1

        if not r["scores"]["hallucination_check"]:
            hallucinations += 1

    hallucination_rate = hallucinations / total if total > 0 else 0.0

    summary = {
        "total_cases": total,
        "avg_retrieval_precision": avg_precision,
        "price_accuracy_breakdown": price_accuracy_counts,
        "hallucination_rate": hallucination_rate,
        "details": results
    }

    print(f"[RAG Scorer] Batch complete: {total} cases")
    print(f"[RAG Scorer] Avg Precision: {avg_precision:.2f}")
    print(f"[RAG Scorer] Hallucination Rate: {hallucination_rate:.2%}")

    return summary
