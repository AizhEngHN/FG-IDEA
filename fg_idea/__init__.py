"""Feedback-Guided I-Ching Divination Evolutionary Algorithm."""

from ._core import run as _run_frozen

__all__ = ["run"]


def run(evaluator, seed, population_size=100):
    """Run the paper's FG-IDEA configuration with a supplied evaluator."""
    return _run_frozen(evaluator, seed, population_size)
