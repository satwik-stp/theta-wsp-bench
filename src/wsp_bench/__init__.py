"""WSP-Bench: Unified 6-axis evaluation harness for Weight-Space Foundation Models."""

from wsp_bench.scorecard import AXIS_WEIGHTS, compute_composite_score, format_leaderboard_markdown

__all__ = [
    "AXIS_WEIGHTS",
    "compute_composite_score",
    "format_leaderboard_markdown",
]
__version__ = "0.1.0"
