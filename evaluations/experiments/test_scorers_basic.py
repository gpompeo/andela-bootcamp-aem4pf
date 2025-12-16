"""Basic tests for Langfuse scorers

Simple smoke tests to verify scorers work without requiring full Langfuse setup.
These tests use mock Langfuse client to avoid API calls.
"""

import pytest
from unittest.mock import MagicMock


def test_rag_accuracy_scorer_basic():
    """Test RAG accuracy scorer with mock Langfuse client"""
    from evaluations.scorers.rag_accuracy_scorer import score_rag_retrieval

    # Mock Langfuse client
    mock_langfuse = MagicMock()

    # Test data
    response = "The iPhone 15 Pro Max is priced at $1199.99 and is currently in stock with 45 units."
    expected = {
        "product_name": "iPhone 15 Pro Max",
        "approximate_price": 1199.99,
        "should_mention_price": True,
        "should_mention_stock": True
    }

    # Score (will use real OpenAI API if OPENAI_API_KEY is set)
    scores = score_rag_retrieval(
        response=response,
        expected=expected,
        langfuse_client=mock_langfuse
        # No trace_id = no Langfuse logging attempted
    )

    # Verify score structure
    assert "retrieval_precision" in scores
    assert "price_accuracy" in scores
    assert "hallucination_check" in scores
    assert "reasoning" in scores

    # Verify types
    assert isinstance(scores["retrieval_precision"], float)
    assert 0.0 <= scores["retrieval_precision"] <= 1.0
    assert scores["price_accuracy"] in ["exact", "close", "wrong", "n/a"]
    assert isinstance(scores["hallucination_check"], bool)

    print(f"[Test] RAG Scorer returned: {scores}")


def test_context_extraction_scorer_basic():
    """Test context extraction scorer with mock Langfuse client"""
    from evaluations.scorers.context_extraction_scorer import score_context_extraction

    # Mock Langfuse client
    mock_langfuse = MagicMock()

    # Test data
    conversation = [
        {"role": "user", "content": "Do you have MacBook Air M2 in stock?"},
        {"role": "assistant", "content": "Yes, MacBook Air M2 is in stock at $1099.99."},
        {"role": "user", "content": "I'll take 2"}
    ]

    order_created = {
        "product_name": "MacBook Air M2",
        "quantity": 2,
        "unit_price": 1099.99,
        "total_price": 2199.98
    }

    expected = {
        "should_extract_product": "MacBook Air M2",
        "should_extract_quantity": 2,
        "should_extract_price": 1099.99,
        "should_not_reask_product": True
    }

    # Score
    scores = score_context_extraction(
        conversation=conversation,
        order_created=order_created,
        expected=expected,
        langfuse_client=mock_langfuse
    )

    # Verify score structure
    assert "extraction_accuracy" in scores
    assert "no_reasking" in scores
    assert "context_awareness" in scores
    assert "reasoning" in scores
    assert "reasking_evidence" in scores

    # Verify types
    assert isinstance(scores["extraction_accuracy"], float)
    assert 0.0 <= scores["extraction_accuracy"] <= 1.0
    assert isinstance(scores["no_reasking"], bool)
    assert scores["context_awareness"] in ["excellent", "good", "poor"]
    assert isinstance(scores["reasking_evidence"], list)

    print(f"[Test] Context Scorer returned: {scores}")


def test_detect_reasking_patterns():
    """Test re-asking pattern detection"""
    from evaluations.scorers.context_extraction_scorer import detect_reasking_patterns

    # Case 1: No re-asking (GOOD)
    good_conversation = [
        {"role": "user", "content": "Show me MacBook Air M2"},
        {"role": "assistant", "content": "MacBook Air M2 is $1099.99. How many would you like?"},
        {"role": "user", "content": "I'll take 2"},
        {"role": "assistant", "content": "Creating order for 2 MacBook Air M2 units..."}
    ]

    reasking, evidence = detect_reasking_patterns(good_conversation)
    assert reasking is False, "Should not detect re-asking in good conversation"
    assert len(evidence) == 0, "Should have no evidence"

    # Case 2: Re-asking detected (BAD)
    bad_conversation = [
        {"role": "user", "content": "I want to buy one"},
        {"role": "assistant", "content": "Sure! Which product would you like to purchase?"}
    ]

    reasking, evidence = detect_reasking_patterns(bad_conversation)
    assert reasking is True, "Should detect re-asking"
    assert len(evidence) > 0, "Should have evidence"
    print(f"[Test] Detected re-asking: {evidence}")


def test_product_relevance_scorer():
    """Test product relevance scoring"""
    from evaluations.scorers.rag_accuracy_scorer import score_product_relevance

    mock_langfuse = MagicMock()

    query = "Show me laptops"
    products_returned = [
        {"name": "MacBook Air M2", "category": "electronics", "price": 1099.99},
        {"name": "Dell XPS 15", "category": "electronics", "price": 1799.99}
    ]
    expected = {
        "expected_categories": ["electronics"]
    }

    relevance_score = score_product_relevance(
        query=query,
        products_returned=products_returned,
        expected=expected,
        langfuse_client=mock_langfuse
    )

    assert isinstance(relevance_score, float)
    assert 0.0 <= relevance_score <= 1.0
    print(f"[Test] Product relevance score: {relevance_score}")


if __name__ == "__main__":
    print("Running basic scorer tests...\n")

    print("=" * 60)
    print("Test 1: RAG Accuracy Scorer")
    print("=" * 60)
    test_rag_accuracy_scorer_basic()

    print("\n" + "=" * 60)
    print("Test 2: Context Extraction Scorer")
    print("=" * 60)
    test_context_extraction_scorer_basic()

    print("\n" + "=" * 60)
    print("Test 3: Re-asking Pattern Detection")
    print("=" * 60)
    test_detect_reasking_patterns()

    print("\n" + "=" * 60)
    print("Test 4: Product Relevance Scorer")
    print("=" * 60)
    test_product_relevance_scorer()

    print("\n" + "=" * 60)
    print("All tests passed!")
    print("=" * 60)
