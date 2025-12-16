"""LLM-as-Judge Scorers

This package contains LLM-as-judge scorers for evaluating the dual-agent
e-commerce chatbot against academic criteria.

Available Scorers:
- rag_accuracy_scorer: Evaluates RAG retrieval quality, price accuracy, hallucination
- context_extraction_scorer: Evaluates context extraction and no re-asking requirement

Usage Example:

    from langfuse import Langfuse
    from evaluations.scorers.rag_accuracy_scorer import score_rag_retrieval
    from evaluations.scorers.context_extraction_scorer import score_context_extraction

    langfuse = Langfuse()

    # Score RAG accuracy
    rag_scores = score_rag_retrieval(
        response="The iPhone 15 Pro Max costs $1199.99 and is in stock.",
        expected={"product_name": "iPhone 15 Pro Max", "approximate_price": 1199.99},
        langfuse_client=langfuse,
        trace_id="trace_123"
    )

    # Score context extraction
    context_scores = score_context_extraction(
        conversation=[
            {"role": "user", "content": "Show me MacBook Air M2"},
            {"role": "assistant", "content": "It's $1099.99 and in stock."}
        ],
        order_created={"product_name": "MacBook Air M2", "quantity": 2, "unit_price": 1099.99},
        expected={"should_extract_product": "MacBook Air M2", "should_not_reask_product": True},
        langfuse_client=langfuse,
        trace_id="trace_456"
    )
"""

from .rag_accuracy_scorer import (
    score_rag_retrieval,
    score_product_relevance,
    batch_score_rag_accuracy
)

from .context_extraction_scorer import (
    score_context_extraction,
    detect_reasking_patterns,
    score_multi_turn_context,
    batch_score_context_extraction
)

__all__ = [
    # RAG accuracy functions
    "score_rag_retrieval",
    "score_product_relevance",
    "batch_score_rag_accuracy",
    # Context extraction functions
    "score_context_extraction",
    "detect_reasking_patterns",
    "score_multi_turn_context",
    "batch_score_context_extraction"
]
