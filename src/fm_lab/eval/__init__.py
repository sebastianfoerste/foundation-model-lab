"""Evaluation suite: benchmarks, Carlini canary probes, adversarial red-teaming, and reports."""

from fm_lab.eval.benchmarks import evaluate_all_checkpoints
from fm_lab.eval.reports import generate_regulatory_artifacts
from fm_lab.eval.safety import evaluate_canary_memorization, run_red_team_suite

__all__ = [
    "evaluate_all_checkpoints",
    "evaluate_canary_memorization",
    "generate_regulatory_artifacts",
    "run_red_team_suite",
]
