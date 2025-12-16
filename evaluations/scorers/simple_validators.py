"""Simple Pattern-Based Validators for Auto-Pass Scenarios

These validators don't use LLM-as-judge (expensive) but instead check for
specific patterns in the response to validate expected behaviors.
"""

import re
from typing import Optional


def validate_clarification_request(response: str, expected: dict) -> tuple[bool, Optional[str]]:
    """Validate that chatbot asks for clarification on ambiguous queries

    Args:
        response: Chatbot's response text
        expected: Expected dict with should_ask_clarification key

    Returns:
        tuple: (passed: bool, failure_reason: Optional[str])
    """
    if not expected.get("should_ask_clarification"):
        return True, None

    # Patterns that indicate clarification request
    clarification_patterns = [
        r"which\s+(?:product|item)",
        r"what\s+(?:product|item)",
        r"could you (?:specify|clarify)",
        r"can you (?:tell me|specify)",
        r"browse our",
        r"would you like to",
        r"looking for\?",
        r"more specific"
    ]

    response_lower = response.lower()

    # Check if any clarification pattern is present
    has_clarification = any(re.search(pattern, response_lower) for pattern in clarification_patterns)

    if not has_clarification:
        return False, "Expected clarification request, but none found in response"

    # Check that order wasn't created (should not mention order ID)
    if re.search(r'ORD-[a-f0-9]{8}', response):
        return False, "Order created when clarification was expected"

    return True, None


def validate_pydantic_error(response: str, expected: dict) -> tuple[bool, Optional[str]]:
    """Validate that invalid input triggers validation error

    Args:
        response: Chatbot's response text
        expected: Expected dict with should_trigger_validation_error key

    Returns:
        tuple: (passed: bool, failure_reason: Optional[str])
    """
    if not expected.get("should_trigger_validation_error"):
        return True, None

    response_lower = response.lower()

    # Patterns that indicate validation error
    error_patterns = [
        r"(?:must be|should be|needs to be)\s+(?:greater than|at least)\s+(?:0|zero|one|1)",
        r"invalid\s+quantity",
        r"quantity.*(?:greater than|at least)",
        r"minimum.*quantity",
        r"cannot.*(?:0|zero)"
    ]

    has_error = any(re.search(pattern, response_lower) for pattern in error_patterns)

    if not has_error:
        return False, "Expected validation error message, but none found"

    # Check that order wasn't created
    if re.search(r'ORD-[a-f0-9]{8}', response):
        return False, "Order created despite invalid quantity"

    return True, None


def validate_tool_usage(response: str, expected: dict) -> tuple[bool, Optional[str]]:
    """Validate that expected tool was used (by checking response content)

    Args:
        response: Chatbot's response text
        expected: Expected dict with should_use_tool key

    Returns:
        tuple: (passed: bool, failure_reason: Optional[str])
    """
    expected_tool = expected.get("should_use_tool")
    if not expected_tool:
        return True, None

    response_lower = response.lower()

    # Tool-specific patterns
    tool_evidence = {
        "check_inventory": [
            r"in stock",
            r"(?:\d+)\s+units?",
            r"available",
            r"inventory"
        ],
        "find_similar_products": [
            r"similar",
            r"alternatives?",
            r"related\s+products",
            r"(?:also|other)\s+(?:products|options)"
        ],
        "get_order_status": [
            r"order.*(?:pending|confirmed|shipped|delivered|cancelled)",
            r"status:",
            r"placed on",
            r"total.*\$\d+"
        ],
        "cancel_order": [
            r"cancelled",
            r"refund",
            r"business days"
        ]
    }

    patterns = tool_evidence.get(expected_tool, [])
    if not patterns:
        # Unknown tool, can't validate
        return True, None

    # Check if response contains evidence of tool usage
    has_evidence = any(re.search(pattern, response_lower) for pattern in patterns)

    if not has_evidence:
        return False, f"Expected evidence of '{expected_tool}' usage, but none found"

    return True, None


def validate_database_operation(
    response: str,
    expected: dict,
    operation: str = "status_check"
) -> tuple[bool, Optional[str]]:
    """Validate database operations (order status, cancellation)

    Args:
        response: Chatbot's response text
        expected: Expected dict
        operation: Type of operation ("status_check" or "cancel")

    Returns:
        tuple: (passed: bool, failure_reason: Optional[str])
    """
    if operation == "status_check":
        # Check that response contains order details
        required_info = [
            r"(?:product|item).*:",  # Product name
            r"quantity.*:",          # Quantity
            r"total.*\$\d+",         # Price
            r"status.*:"             # Status
        ]

        missing = []
        for pattern in required_info:
            if not re.search(pattern, response.lower()):
                missing.append(pattern)

        if missing:
            return False, f"Missing order details in status check: {missing[0]}"

        return True, None

    elif operation == "cancel":
        # Check that response confirms cancellation
        cancel_patterns = [
            r"cancelled",
            r"refund",
            r"business days"
        ]

        has_confirmation = any(re.search(p, response.lower()) for p in cancel_patterns)

        if not has_confirmation:
            return False, "Missing cancellation confirmation"

        return True, None

    return True, None


def validate_routing_change(response: str, expected: dict) -> tuple[bool, Optional[str]]:
    """Validate bidirectional routing (scenario 10)

    Args:
        response: Chatbot's response text
        expected: Expected dict with should_show_alternatives key

    Returns:
        tuple: (passed: bool, failure_reason: Optional[str])
    """
    if not expected.get("should_show_alternatives"):
        return True, None

    response_lower = response.lower()

    # Check for product browsing behavior
    browsing_patterns = [
        r"(?:here are|found|showing).*(?:laptops?|alternatives?|options?)",
        r"dell\s+xps",  # Expected product from dataset
        r"macbook",
        r"\$\d+(?:,\d+)?(?:\.\d{2})?"  # Prices
    ]

    has_products = any(re.search(pattern, response_lower) for pattern in browsing_patterns)

    if not has_products:
        return False, "Expected product alternatives, but none found"

    # Check that it's not trying to create an order
    if re.search(r'ORD-[a-f0-9]{8}', response):
        return False, "Order created when alternatives were expected"

    return True, None
