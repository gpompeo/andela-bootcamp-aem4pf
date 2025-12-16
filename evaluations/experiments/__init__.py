"""Evaluation Experiments Package

Orchestration scripts for running LLM-as-Judge evaluation experiments on the
dual-agent e-commerce chatbot.

Main modules:
- run_critical_eval: Run critical scenarios evaluation
"""

from .run_critical_eval import EvaluationRunner

__all__ = ["EvaluationRunner"]
