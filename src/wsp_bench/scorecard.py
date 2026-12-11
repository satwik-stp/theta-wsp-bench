"""WSP-Bench 6-axis scoring rules and standardized leaderboard formatter."""

from __future__ import annotations

from typing import Any

AXIS_NAMES: dict[str, str] = {
    "fidelity": "Axis 1: Fidelity & Calibration",
    "conditioning": "Axis 2: Conditioning & LAPE Robustness",
    "symmetry": "Axis 3: Symmetry & Latent Geometry",
    "forensics": "Axis 4: Forensics & Provenance",
    "repair": "Axis 5: Surgical Few-Shot Repair",
    "compression_systems": "Axis 6: Compression, Cross-Modality & Systems",
}

AXIS_WEIGHTS: dict[str, float] = {
    "fidelity": 1.0 / 6.0,
    "conditioning": 1.0 / 6.0,
    "symmetry": 1.0 / 6.0,
    "forensics": 1.0 / 6.0,
    "repair": 1.0 / 6.0,
    "compression_systems": 1.0 / 6.0,
}


def compute_composite_score(axis_scores: dict[str, float]) -> float:
    """Compute equally weighted 0-100 composite WSP-Bench score across all 6 axes."""
    total = sum(float(axis_scores[k]) * w for k, w in AXIS_WEIGHTS.items())
    return round(total, 2)


def format_leaderboard_markdown(scorecard: dict[str, Any]) -> str:
    """Format a WSP-Bench scorecard JSON into a clean Markdown leaderboard table."""
    lines = [
        "| Model / Configuration | Fidelity | Cond. & LAPE | Symmetry | Forensics | Repair | Comp. & Sys. | **WSP-Bench** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    entries = sorted(
        scorecard["models"].items(),
        key=lambda kv: kv[1]["composite_score"],
        reverse=True,
    )
    for name, entry in entries:
        ax = entry["axis_scores"]
        lines.append(
            f"| {name} | {ax['fidelity']:.1f} | {ax['conditioning']:.1f} | "
            f"{ax['symmetry']:.1f} | {ax['forensics']:.1f} | {ax['repair']:.1f} | "
            f"{ax['compression_systems']:.1f} | **{entry['composite_score']:.1f}** |"
        )
    return "\n".join(lines)
