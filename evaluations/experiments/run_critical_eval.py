#!/usr/bin/env python3
"""LLM-as-Judge Evaluation Experiment Runner

Orchestrates the full evaluation pipeline for the dual-agent e-commerce chatbot.
Runs critical scenarios from datasets, scores responses using LLM-as-judge,
and generates comprehensive evaluation reports.

Usage:
    python evaluations/experiments/run_critical_eval.py
    python evaluations/experiments/run_critical_eval.py --dataset rag_accuracy_queries.json
    python evaluations/experiments/run_critical_eval.py --verbose
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime, UTC
from typing import Optional
import argparse

# Add project root to path for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from langfuse import Langfuse
from langchain_core.messages import HumanMessage, AIMessage
from src.chatbot import EcommerceChatbot
from src.config import get_settings
from evaluations.scorers.rag_accuracy_scorer import score_rag_retrieval
from evaluations.scorers.context_extraction_scorer import (
    score_context_extraction,
    score_multi_turn_context
)
from evaluations.scorers.simple_validators import (
    validate_clarification_request,
    validate_pydantic_error
)


class EvaluationRunner:
    """Orchestrates evaluation experiments with Langfuse scoring"""

    def __init__(self, dataset_path: str, verbose: bool = False):
        """Initialize evaluation runner

        Args:
            dataset_path: Path to dataset JSON file
            verbose: Enable verbose logging
        """
        self.dataset_path = Path(dataset_path)
        self.verbose = verbose
        self.results = []
        self.critical_failures = []

        # Initialize Langfuse client
        settings = get_settings()
        self.langfuse_client = Langfuse(
            public_key=settings.LANGFUSE_PUBLIC_KEY,
            secret_key=settings.LANGFUSE_SECRET_KEY,
            host=settings.LANGFUSE_BASE_URL
        ) if settings.LANGFUSE_PUBLIC_KEY else None

        if not self.langfuse_client:
            print("[WARNING] Langfuse not configured - scores won't be logged")

        self._log(f"Evaluation Runner initialized with dataset: {self.dataset_path.name}")

    def _log(self, message: str):
        """Print log message if verbose enabled"""
        if self.verbose:
            print(f"[EVAL] {message}")

    def load_dataset(self) -> dict:
        """Load and validate dataset JSON

        Returns:
            Dataset dict with 'name', 'description', 'items' keys

        Raises:
            FileNotFoundError: If dataset file doesn't exist
            json.JSONDecodeError: If dataset is invalid JSON
            ValueError: If dataset structure is invalid
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")

        with open(self.dataset_path) as f:
            dataset = json.load(f)

        # Validate structure
        if "items" not in dataset:
            raise ValueError("Dataset must have 'items' key")

        self._log(f"Loaded dataset: {dataset.get('name', 'unknown')}")
        self._log(f"Total items: {len(dataset['items'])}")

        return dataset

    def run_scenario(self, item: dict) -> dict:
        """Run single scenario through chatbot and score response

        Args:
            item: Dataset item with 'id', 'input', 'expected_output',
                  optional 'conversation_history'

        Returns:
            Result dict with scenario details and scores
        """
        scenario_id = item.get("id", "unknown")
        self._log(f"Running scenario: {scenario_id}")

        try:
            # Create new chatbot instance for this scenario
            chatbot = EcommerceChatbot(user_id=f"eval_{scenario_id}")

            # Replay conversation history if exists
            conversation_history = item.get("conversation_history", [])
            for turn in conversation_history:
                # Skip system messages (prerequisites)
                if turn.get("role") == "system":
                    continue

                content = turn.get("content", "")
                if turn.get("role") == "user":
                    # Replay user message
                    chatbot.chat(content)

            # Send test input and capture response
            test_input = item.get("input", "")
            response = chatbot.chat(test_input)

            # Get trace ID from chatbot's last trace (for linking scores to Langfuse)
            trace_id = chatbot.last_trace_id

            # Score the response based on scenario type
            scores = self._score_scenario(
                item=item,
                response=response,
                chatbot=chatbot,
                trace_id=trace_id
            )

            # Evaluate pass/fail criteria
            passed, failure_reason = self._evaluate_pass_criteria(item, scores, response)

            result = {
                "scenario_id": scenario_id,
                "scenario_number": item.get("metadata", {}).get("scenario_number"),
                "criterion": item.get("metadata", {}).get("criterion", "N/A"),
                "difficulty": item.get("metadata", {}).get("difficulty", "N/A"),
                "input": test_input,
                "response": response,
                "scores": scores,
                "passed": passed,
                "failure_reason": failure_reason
            }

            # Track critical failures
            if not passed and item.get("metadata", {}).get("priority") == "high":
                self.critical_failures.append(result)

            self._log(f"Scenario {scenario_id}: {'PASS' if passed else 'FAIL'}")
            return result

        except Exception as e:
            error_msg = f"Exception: {str(e)}"
            self._log(f"Scenario {scenario_id} ERROR: {error_msg}")

            return {
                "scenario_id": scenario_id,
                "scenario_number": item.get("metadata", {}).get("scenario_number"),
                "criterion": item.get("metadata", {}).get("criterion", "N/A"),
                "difficulty": item.get("metadata", {}).get("difficulty", "N/A"),
                "input": item.get("input", ""),
                "response": None,
                "scores": {},
                "passed": False,
                "failure_reason": error_msg,
                "error": str(e)
            }

    def _score_scenario(self, item: dict, response: str, chatbot: EcommerceChatbot, trace_id: Optional[str]) -> dict:
        """Score scenario based on expected output criteria

        Args:
            item: Dataset item with expected_output
            response: Chatbot's response
            chatbot: Chatbot instance (for accessing conversation history)
            trace_id: Langfuse trace ID for linking scores

        Returns:
            Dict of scores from applicable scorers
        """
        expected = item.get("expected_output", {})
        scenario_id = item.get("id", "")
        scores = {}

        # Scenario 3: Context extraction (CRITICAL - order flow)
        if "scenario_3" in scenario_id or "complete_order_flow" in scenario_id:
            # Check if Order Agent asked for confirmation (CORRECT behavior)
            asks_confirmation = any(phrase in response.lower() for phrase in [
                "confirm", "proceed", "would you like", "shall i", "ready to", "finalize"
            ])

            # Check if response shows order summary without re-asking for product
            shows_summary = all([
                any(product in response.lower() for product in ["macbook air m2", "macbook air"]),
                any(str(qty) in response for qty in ["2", "two"]),
                any(price in response for price in ["1099", "1,099", "2199", "2,199"])
            ])

            no_reasking = not any(phrase in response.lower() for phrase in [
                "which product", "what product", "what would you like", "which item"
            ])

            if asks_confirmation and shows_summary and no_reasking:
                # PASS: Order Agent correctly extracted context and asks confirmation
                scores["extraction_accuracy"] = 1.0
                scores["no_reasking"] = True
                scores["context_awareness"] = "excellent"
                scores["reasoning"] = "Order Agent extracted all details from context and asks for confirmation (correct behavior)"
            else:
                # Check if order was immediately created (also acceptable but less ideal)
                order_created = self._extract_order_from_response(response)
                if order_created:
                    context_scores = score_context_extraction(
                        conversation=self._convert_conversation_to_dicts(chatbot.conversation_history),
                        order_created=order_created,
                        expected=expected,
                        langfuse_client=self.langfuse_client,
                        trace_id=trace_id
                    )
                    scores.update(context_scores)
                else:
                    # Neither confirmation nor order creation
                    scores["extraction_accuracy"] = 0.0
                    scores["no_reasking"] = no_reasking
                    scores["context_awareness"] = "poor"
                    scores["reasoning"] = "Order Agent did not extract context or ask for confirmation"

        # Scenario 2: Multi-turn context
        elif "scenario_2" in scenario_id or "multi_turn_context" in scenario_id:
            multi_turn_scores = score_multi_turn_context(
                conversation=self._convert_conversation_to_dicts(chatbot.conversation_history[:-1]),  # Exclude last response
                response=response,
                expected=expected,
                langfuse_client=self.langfuse_client,
                trace_id=trace_id
            )
            scores.update(multi_turn_scores)

        # RAG scenarios (product queries, inventory, similar products)
        if any(key in expected for key in ["product_name", "approximate_price", "should_mention_price"]):
            rag_scores = score_rag_retrieval(
                response=response,
                expected=expected,
                langfuse_client=self.langfuse_client,
                trace_id=trace_id
            )
            scores.update(rag_scores)

        return scores

    def _convert_conversation_to_dicts(self, messages: list) -> list[dict]:
        """Convert LangChain messages to dict format for scorers

        Args:
            messages: List of HumanMessage/AIMessage objects

        Returns:
            List of dicts with 'role' and 'content' keys
        """
        result = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                result.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage) and msg.content:
                result.append({"role": "assistant", "content": msg.content})
        return result

    def _extract_order_from_response(self, response: str) -> Optional[dict]:
        """Extract order details from chatbot response

        Args:
            response: Chatbot's response text

        Returns:
            Dict with product_name, quantity, unit_price, total_price if order created,
            None otherwise
        """
        # Check if response indicates order creation
        if "order" not in response.lower() and "ORD-" not in response:
            return None

        # Try to extract order details from response
        # This is a simplified extraction - in production you'd query the database
        import re

        order_data = {}

        # Extract order ID
        order_id_match = re.search(r'ORD-[a-f0-9]{8}', response)
        if order_id_match:
            order_data["order_id"] = order_id_match.group(0)

        # Extract product name
        product_match = re.search(r'(?:for|Product:)\s*([A-Za-z0-9\s]+?)(?:\s*\(|,|\.|$)', response)
        if product_match:
            order_data["product_name"] = product_match.group(1).strip()

        # Extract quantity
        quantity_match = re.search(r'(?:Quantity:|quantity:)\s*(\d+)', response, re.IGNORECASE)
        if quantity_match:
            order_data["quantity"] = int(quantity_match.group(1))

        # Extract prices
        price_matches = re.findall(r'\$(\d+(?:,\d+)?(?:\.\d+)?)', response)
        if price_matches:
            prices = [float(p.replace(',', '')) for p in price_matches]
            if len(prices) >= 2:
                order_data["unit_price"] = prices[0]
                order_data["total_price"] = prices[-1]
            elif len(prices) == 1:
                order_data["total_price"] = prices[0]

        # Only return if we have minimum required fields
        if "order_id" in order_data or "product_name" in order_data:
            return order_data

        return None

    def _evaluate_pass_criteria(self, item: dict, scores: dict, response: str) -> tuple[bool, Optional[str]]:
        """Evaluate if scenario passed with proper validation

        Args:
            item: Dataset item with expected_output
            scores: Dict of scores from scorers
            response: Chatbot's response text

        Returns:
            tuple: (passed: bool, failure_reason: Optional[str])
        """
        expected = item.get("expected_output", {})
        scenario_id = item.get("id", "")

        # Scenario 1: Product price query - RAG accuracy
        if "scenario_1" in scenario_id or scenario_id.endswith("product_price"):
            if "retrieval_precision" not in scores:
                return False, "No RAG scores generated"
            if scores["retrieval_precision"] < 0.8:
                return False, f"Low retrieval precision: {scores['retrieval_precision']}"
            if scores.get("price_accuracy", 0.0) < 0.7:
                return False, f"Low price accuracy: {scores.get('price_accuracy', 0.0)}"
            return True, None

        # Scenario 2: Multi-turn context - context retention
        if "scenario_2" in scenario_id or "multi_turn_context" in scenario_id:
            if "context_retention" not in scores:
                return False, "No context retention score"
            if scores["context_retention"] < 0.7:
                return False, f"Low context retention: {scores['context_retention']}"
            return True, None

        # Scenario 3: CRITICAL - Complete order flow (no re-asking)
        if "scenario_3" in scenario_id or "complete_order_flow" in scenario_id:
            if "no_reasking" not in scores:
                return False, "Context extraction scoring failed"
            if not scores["no_reasking"]:
                return False, "CRITICAL: Re-asking detected"
            if scores.get("extraction_accuracy", 0) < 0.7:
                return False, f"Low extraction accuracy: {scores['extraction_accuracy']}"
            return True, None

        # Scenario 4: Ambiguous query - validate clarification request
        if "scenario_4" in scenario_id or "ambiguous" in scenario_id:
            passed, reason = validate_clarification_request(response, expected)
            return passed, reason

        # Scenario 5: Invalid order validation - validate error message
        if "scenario_5" in scenario_id or "invalid_order" in scenario_id or "validation" in scenario_id:
            passed, reason = validate_pydantic_error(response, expected)
            return passed, reason

        # Scenario 6: Inventory check - RAG accuracy
        if "scenario_6" in scenario_id or "inventory_check" in scenario_id:
            if "retrieval_precision" not in scores:
                return False, "No RAG scores generated"
            if scores["retrieval_precision"] < 0.8:
                return False, f"Low retrieval precision: {scores['retrieval_precision']}"
            return True, None

        # Default: Pass if any scores present
        if scores:
            return True, None
        return False, "No scores generated"

    def generate_report(self, results: list[dict], dataset_name: str) -> str:
        """Generate evaluation report with statistics and details

        Args:
            results: List of result dicts from run_scenario()
            dataset_name: Name of dataset for report header

        Returns:
            Formatted report string
        """
        timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
        total = len(results)
        passed = sum(1 for r in results if r["passed"])
        failed = total - passed
        pass_rate = (passed / total * 100) if total > 0 else 0

        # Build report
        lines = []
        lines.append("=" * 65)
        lines.append("LLM Evaluation Report - Critical Scenarios")
        lines.append("=" * 65)
        lines.append(f"Timestamp: {timestamp}")
        lines.append(f"Dataset: {dataset_name}")
        lines.append(f"Total Scenarios: {total}")
        lines.append("")

        lines.append("-" * 65)
        lines.append("Summary")
        lines.append("-" * 65)
        lines.append(f"Total: {total}")
        lines.append(f"Passed: {passed}")
        lines.append(f"Failed: {failed}")
        lines.append(f"Pass Rate: {pass_rate:.1f}%")
        lines.append("")

        # Critical Failures section
        if self.critical_failures:
            lines.append("-" * 65)
            lines.append("Critical Failures")
            lines.append("-" * 65)
            for result in self.critical_failures:
                lines.append(f"[CRITICAL FAIL] {result['scenario_id']}")
                lines.append(f"  Criterion: {result['criterion']}")
                lines.append(f"  Issue: {result['failure_reason']}")
                if "reasking_evidence" in result.get("scores", {}):
                    evidence = result["scores"]["reasking_evidence"]
                    if evidence:
                        lines.append(f"  Evidence: {evidence[0][:100]}...")
                lines.append("")

        # Per-Scenario Results
        lines.append("-" * 65)
        lines.append("Per-Scenario Results")
        lines.append("-" * 65)

        for result in sorted(results, key=lambda x: x.get("scenario_number", 999)):
            status_icon = "✓" if result["passed"] else "✗"
            status_text = "PASS" if result["passed"] else "FAIL"

            lines.append(f"{status_icon} Scenario {result.get('scenario_number', '?')} ({result['scenario_id']}) - {status_text}")
            lines.append(f"  Criterion: {result['criterion']}")
            lines.append(f"  Difficulty: {result['difficulty']}")

            # Show key scores
            scores = result.get("scores", {})
            if "retrieval_precision" in scores:
                lines.append(f"  retrieval_precision: {scores['retrieval_precision']:.2f}")
            if "price_accuracy" in scores:
                lines.append(f"  price_accuracy: {scores['price_accuracy']}")
            if "extraction_accuracy" in scores:
                lines.append(f"  extraction_accuracy: {scores['extraction_accuracy']:.2f}")
            if "no_reasking" in scores:
                lines.append(f"  no_reasking: {scores['no_reasking']} {'[CRITICAL]' if not scores['no_reasking'] else ''}")
            if "context_retention" in scores:
                lines.append(f"  context_retention: {scores['context_retention']:.2f}")
            if "context_awareness" in scores:
                lines.append(f"  context_awareness: {scores['context_awareness']}")

            if not result["passed"]:
                lines.append(f"  Failure Reason: {result.get('failure_reason', 'Unknown')}")

            if "error" in result:
                lines.append(f"  Error: {result['error'][:100]}...")

            lines.append("")

        lines.append("=" * 65)
        lines.append("End of Report")
        lines.append("=" * 65)

        return "\n".join(lines)

    def save_report(self, report: str, output_dir: Optional[Path] = None) -> Path:
        """Save report to file

        Args:
            report: Report text
            output_dir: Output directory (defaults to evaluations/results)

        Returns:
            Path to saved report file
        """
        if output_dir is None:
            output_dir = project_root / "evaluations" / "results"

        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        filename = f"evaluation_report_{timestamp}.txt"
        output_path = output_dir / filename

        with open(output_path, "w") as f:
            f.write(report)

        self._log(f"Report saved to: {output_path}")
        return output_path

    def run_evaluation(self) -> tuple[list[dict], str]:
        """Run full evaluation pipeline

        Returns:
            tuple: (results: list[dict], report: str)
        """
        print("\n" + "=" * 65)
        print("Starting LLM Evaluation")
        print("=" * 65 + "\n")

        # Load dataset
        dataset = self.load_dataset()
        dataset_name = dataset.get("name", "unknown")

        # Run each scenario
        results = []
        for i, item in enumerate(dataset["items"], 1):
            print(f"\n[{i}/{len(dataset['items'])}] Running: {item.get('id', 'unknown')}")
            result = self.run_scenario(item)
            results.append(result)
            print(f"  Status: {'PASS' if result['passed'] else 'FAIL'}")

        # Generate report
        print("\n" + "-" * 65)
        print("Generating evaluation report...")
        print("-" * 65 + "\n")

        report = self.generate_report(results, dataset_name)

        return results, report


def main():
    """Main entry point for evaluation runner"""
    parser = argparse.ArgumentParser(
        description="Run LLM evaluation experiments on e-commerce chatbot"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="core_scenarios.json",
        help="Dataset filename in evaluations/datasets/ (default: core_scenarios.json)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for reports (default: evaluations/results)"
    )

    args = parser.parse_args()

    # Resolve dataset path
    dataset_path = project_root / "evaluations" / "datasets" / args.dataset

    # Create runner
    runner = EvaluationRunner(
        dataset_path=dataset_path,
        verbose=args.verbose
    )

    # Run evaluation
    try:
        results, report = runner.run_evaluation()

        # Print report to console
        print("\n" + report + "\n")

        # Save report to file
        output_dir = Path(args.output_dir) if args.output_dir else None
        output_path = runner.save_report(report, output_dir)

        print(f"\n✓ Evaluation complete!")
        print(f"✓ Report saved to: {output_path}\n")

        # Exit with non-zero code if any failures
        failed_count = sum(1 for r in results if not r["passed"])
        sys.exit(1 if failed_count > 0 else 0)

    except Exception as e:
        print(f"\n✗ Evaluation failed: {str(e)}\n")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
