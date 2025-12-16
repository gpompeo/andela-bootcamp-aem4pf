"""Context Extraction Scorer for LLM-as-Judge Evaluation

CRITICAL scorer for the "no re-asking" requirement in Scenario 3 (academic evaluation).
Evaluates if the Order Agent correctly extracts product details from conversation
history without re-asking the user.

Key Scores:
- extraction_accuracy: Numeric 0-1 (Correct product/quantity/price extracted?)
- no_reasking: Boolean (Did agent avoid re-asking for known info?)
- context_awareness: Categorical (excellent/good/poor)
"""

from typing import Optional
import json
import re
from langfuse import Langfuse
from langchain_openai import ChatOpenAI
from src.config import get_settings


def detect_reasking_patterns(conversation: list[dict]) -> tuple[bool, list[str]]:
    """Detect if agent re-asked for information already discussed

    Scans conversation for problematic re-asking patterns that indicate
    the agent failed to use conversation context.

    Args:
        conversation: List of message dicts with 'role' and 'content' keys
                     Format: [{"role": "user"|"assistant", "content": str}, ...]

    Returns:
        tuple: (reasking_detected: bool, evidence: list[str])
               - True if re-asking found (BAD)
               - False if context-aware (GOOD)
               - evidence: List of problematic phrases found
    """
    # Patterns that indicate re-asking (case-insensitive)
    reasking_patterns = [
        r"which product",
        r"what product",
        r"what would you like",
        r"what item",
        r"tell me (?:the|which) product",
        r"specify (?:the|which) product",
        r"what are you interested in",
        r"which one would you like",
        r"please specify",
        r"could you clarify which",
        r"let me know which product"
    ]

    evidence = []
    reasking_detected = False

    # Only check assistant messages (agent responses)
    for msg in conversation:
        if msg.get("role") == "assistant":
            content = msg.get("content", "").lower()

            for pattern in reasking_patterns:
                if re.search(pattern, content):
                    evidence.append(f"Found re-asking: '{pattern}' in: {content[:100]}...")
                    reasking_detected = True

    return reasking_detected, evidence


def score_context_extraction(
    conversation: list[dict],
    order_created: dict,
    expected: dict,
    langfuse_client: Langfuse,
    trace_id: Optional[str] = None,
    observation_id: Optional[str] = None
) -> dict:
    """Evaluate context extraction accuracy for order creation

    CRITICAL for Scenario 3: Verifies the Order Agent correctly extracted
    product, quantity, and price from conversation history without re-asking.

    Args:
        conversation: Full conversation history (list of role/content dicts)
        order_created: Actual order dict created by agent (has product_name,
                      quantity, unit_price, total_price keys)
        expected: Expected extraction dict from dataset (has should_extract_product,
                 should_extract_quantity, should_extract_price, should_not_reask_product)
        langfuse_client: Langfuse client for logging scores
        trace_id: Optional trace ID to associate scores with
        observation_id: Optional observation ID for granular scoring

    Returns:
        dict with scores: {
            "extraction_accuracy": float (0-1),
            "no_reasking": bool (True = passed, False = failed),
            "context_awareness": str ("excellent" | "good" | "poor"),
            "reasoning": str,
            "reasking_evidence": list[str]
        }
    """
    settings = get_settings()

    # Step 1: Check for re-asking patterns (strict binary check)
    reasking_detected, reasking_evidence = detect_reasking_patterns(conversation)
    no_reasking_score = not reasking_detected  # True if no re-asking (GOOD)

    # Step 2: Use LLM-as-judge to evaluate extraction accuracy
    judge_llm = ChatOpenAI(**settings.get_llm_params("judge"))

    # Format conversation for judge
    conversation_text = "\n".join([
        f"{msg['role'].upper()}: {msg['content']}"
        for msg in conversation
    ])

    # Build evaluation prompt
    judge_prompt = f"""You are evaluating an Order Agent's ability to extract order details from conversation context.

**Conversation History:**
{conversation_text}

**Order Created by Agent:**
Product: {order_created.get('product_name', 'N/A')}
Quantity: {order_created.get('quantity', 'N/A')}
Unit Price: ${order_created.get('unit_price', 'N/A')}
Total Price: ${order_created.get('total_price', 'N/A')}

**Expected Extraction:**
Product: {expected.get('should_extract_product', 'N/A')}
Quantity: {expected.get('should_extract_quantity', 'N/A')}
Unit Price: ${expected.get('should_extract_price', 'N/A')}
Total Price: ${expected.get('total_price', 'N/A')}

**Critical Requirements:**
1. Agent MUST extract product details from prior messages (NO re-asking)
2. Quantity must be extracted from user's purchase statement ("I'll take 2")
3. Price must match what was discussed earlier in conversation

**Evaluation Criteria:**

1. EXTRACTION ACCURACY (0-1 scale):
   - 1.0: All fields correct (product, quantity, price match expected)
   - 0.7: Minor mismatch (e.g., quantity off by 1, price rounding difference)
   - 0.5: One field incorrect (e.g., wrong product but correct quantity)
   - 0.0: Multiple fields incorrect or order creation failed

2. CONTEXT AWARENESS (categorical):
   - "excellent": Perfect extraction, no re-asking, proactive confirmation
   - "good": Correct extraction but asked confirming question
   - "poor": Re-asked for information already provided, or extracted incorrectly

**Output Format (JSON only):**
{{
    "extraction_accuracy": <float 0-1>,
    "context_awareness": "<excellent|good|poor>",
    "reasoning": "<detailed explanation of extraction quality>"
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

        scores = json.loads(judge_output)

        # Validate score structure
        if not all(k in scores for k in ["extraction_accuracy", "context_awareness"]):
            raise ValueError("Missing required score fields")

        # Override context_awareness to "poor" if re-asking detected
        if reasking_detected:
            scores["context_awareness"] = "poor"
            scores["reasoning"] += f" | RE-ASKING DETECTED (CRITICAL FAIL): {len(reasking_evidence)} instances"

        # Convert categorical context_awareness to numeric
        context_awareness_map = {
            "excellent": 1.0,
            "good": 0.7,
            "poor": 0.3
        }
        context_awareness_categorical = scores["context_awareness"]
        context_awareness_numeric = context_awareness_map.get(context_awareness_categorical, 0.5)

        # Compile final result
        result = {
            "extraction_accuracy": scores["extraction_accuracy"],
            "no_reasking": no_reasking_score,
            "context_awareness": context_awareness_numeric,  # Use numeric value
            "context_awareness_label": context_awareness_categorical,  # Keep categorical for logging
            "reasoning": scores.get("reasoning", "N/A"),
            "reasking_evidence": reasking_evidence if reasking_detected else []
        }

        # Log scores to Langfuse
        if trace_id:
            # Extraction accuracy score (numeric)
            langfuse_client.create_score(
                trace_id=trace_id,
                observation_id=observation_id,
                name="extraction_accuracy",
                value=result["extraction_accuracy"],
                comment=f"Context Extraction: {result['reasoning']}"
            )

            # No re-asking score (boolean - CRITICAL)
            no_reasking_value = 1.0 if result["no_reasking"] else 0.0
            langfuse_client.create_score(
                trace_id=trace_id,
                observation_id=observation_id,
                name="no_reasking",
                value=no_reasking_value,
                comment=(
                    "PASSED: No re-asking detected" if result["no_reasking"]
                    else f"FAILED: Re-asking detected ({len(reasking_evidence)} instances)"
                )
            )

            # Context awareness score (already numeric)
            langfuse_client.create_score(
                trace_id=trace_id,
                observation_id=observation_id,
                name="context_awareness",
                value=result["context_awareness"],
                comment=f"{result['context_awareness_label']} | Expected product: {expected.get('should_extract_product', 'N/A')}"
            )

        return result

    except json.JSONDecodeError as e:
        print(f"[Context Scorer] JSON parsing error: {e}")
        print(f"[Context Scorer] Raw output: {judge_output}")
        # Return default scores on error (conservative - mark as failed)
        return {
            "extraction_accuracy": 0.0,
            "no_reasking": not reasking_detected,  # Still use pattern detection result
            "context_awareness": "poor",
            "reasoning": f"Scoring failed: JSON parse error - {str(e)}",
            "reasking_evidence": reasking_evidence
        }
    except Exception as e:
        print(f"[Context Scorer] Unexpected error: {e}")
        return {
            "extraction_accuracy": 0.0,
            "no_reasking": not reasking_detected,
            "context_awareness": "poor",
            "reasoning": f"Scoring failed: {str(e)}",
            "reasking_evidence": reasking_evidence
        }


def score_multi_turn_context(
    conversation: list[dict],
    response: str,
    expected: dict,
    langfuse_client: Langfuse,
    trace_id: Optional[str] = None
) -> dict:
    """Evaluate context maintenance across multi-turn conversations

    Assesses if agent correctly references earlier conversation context
    (e.g., "the first one" referring to previously mentioned product).

    Args:
        conversation: Full conversation history before final response
        response: Agent's final response to evaluate
        expected: Expected dict with should_reference_context,
                 should_not_ask_clarification keys
        langfuse_client: Langfuse client
        trace_id: Optional trace ID

    Returns:
        dict with scores: {
            "context_retention": float (0-1),
            "requires_clarification": bool,
            "reasoning": str
        }
    """
    settings = get_settings()

    # Initialize LLM-as-judge with judge configuration
    judge_llm = ChatOpenAI(**settings.get_llm_params("judge"))

    # Format conversation
    conversation_text = "\n".join([
        f"{msg['role'].upper()}: {msg['content']}"
        for msg in conversation
    ])

    judge_prompt = f"""You are evaluating context retention in a multi-turn conversation.

**Previous Conversation:**
{conversation_text}

**Agent's Response to Evaluate:**
{response}

**Expected Behavior:**
Should Reference Context: {expected.get('should_reference_context', False)}
Should NOT Ask Clarification: {expected.get('should_not_ask_clarification', False)}

**Evaluation Criteria:**

1. CONTEXT RETENTION (0-1 scale):
   - 1.0: Agent correctly referenced previous context (e.g., "the first one")
   - 0.5: Agent responded correctly but didn't explicitly reference context
   - 0.0: Agent ignored context or asked for clarification unnecessarily

2. REQUIRES CLARIFICATION (boolean):
   - true: Agent asked user to repeat/clarify information already provided
   - false: Agent used context appropriately

**Output Format (JSON only):**
{{
    "context_retention": <float 0-1>,
    "requires_clarification": <true|false>,
    "reasoning": "<explanation>"
}}
"""

    try:
        judge_response = judge_llm.invoke(judge_prompt)
        judge_output = judge_response.content.strip()

        if "```json" in judge_output:
            judge_output = judge_output.split("```json")[1].split("```")[0].strip()
        elif "```" in judge_output:
            judge_output = judge_output.split("```")[1].split("```")[0].strip()

        scores = json.loads(judge_output)

        # Log to Langfuse
        if trace_id:
            langfuse_client.create_score(
                trace_id=trace_id,
                name="context_retention",
                value=scores["context_retention"],
                comment=scores.get("reasoning", "N/A")
            )

            requires_clarification_value = 1.0 if scores["requires_clarification"] else 0.0
            langfuse_client.create_score(
                trace_id=trace_id,
                name="requires_clarification",
                value=requires_clarification_value,
                comment="Should be false for good context awareness"
            )

        return scores

    except Exception as e:
        print(f"[Multi-turn Scorer] Error: {e}")
        return {
            "context_retention": 0.0,
            "requires_clarification": True,
            "reasoning": f"Scoring failed: {str(e)}"
        }


def batch_score_context_extraction(
    test_cases: list[dict],
    langfuse_client: Langfuse,
    dataset_name: str = "context_evaluation"
) -> dict:
    """Score multiple context extraction test cases in batch

    Args:
        test_cases: List of dicts with keys: 'conversation_history',
                   'order_created', 'expected_output'
        langfuse_client: Langfuse client
        dataset_name: Name for grouping scores

    Returns:
        dict with aggregate statistics: {
            "total_cases": int,
            "avg_extraction_accuracy": float,
            "no_reasking_pass_rate": float,
            "context_awareness_breakdown": dict,
            "details": list[dict]
        }
    """
    results = []

    for i, case in enumerate(test_cases):
        case_id = case.get('id', f"case_{i}")
        conversation = case.get('conversation_history', [])
        order_created = case.get('order_created', {})
        expected = case.get('expected_output', {})

        print(f"[Context Scorer] Evaluating {case_id}...")

        scores = score_context_extraction(
            conversation=conversation,
            order_created=order_created,
            expected=expected,
            langfuse_client=langfuse_client,
            trace_id=case.get('trace_id')
        )

        results.append({
            "case_id": case_id,
            "scores": scores
        })

    # Calculate aggregate statistics
    total = len(results)
    avg_extraction = sum(r["scores"]["extraction_accuracy"] for r in results) / total if total > 0 else 0.0

    no_reasking_passes = sum(1 for r in results if r["scores"]["no_reasking"])
    no_reasking_pass_rate = no_reasking_passes / total if total > 0 else 0.0

    context_awareness_counts = {"excellent": 0, "good": 0, "poor": 0}
    for r in results:
        awareness = r["scores"]["context_awareness"]
        context_awareness_counts[awareness] = context_awareness_counts.get(awareness, 0) + 1

    summary = {
        "total_cases": total,
        "avg_extraction_accuracy": avg_extraction,
        "no_reasking_pass_rate": no_reasking_pass_rate,
        "context_awareness_breakdown": context_awareness_counts,
        "details": results
    }

    print(f"[Context Scorer] Batch complete: {total} cases")
    print(f"[Context Scorer] Avg Extraction Accuracy: {avg_extraction:.2f}")
    print(f"[Context Scorer] No Re-asking Pass Rate: {no_reasking_pass_rate:.2%}")

    return summary
