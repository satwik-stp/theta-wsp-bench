"""CLI entry point for inspecting and formatting WSP-Bench scorecards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from wsp_bench.scorecard import format_leaderboard_markdown


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="wsp-bench",
        description="WSP-Bench unified 6-axis evaluation harness for Weight-Space Foundation Models.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    rep = sub.add_parser("report", help="Print the formatted 6-axis Markdown leaderboard from a scorecard JSON.")
    rep.add_argument(
        "--scorecard",
        type=Path,
        default=Path("results/wsp_bench_scorecard.json"),
        help="Path to wsp_bench_scorecard.json",
    )

    args = parser.parse_args()
    if args.cmd == "report":
        data = json.loads(args.scorecard.read_text())
        print(format_leaderboard_markdown(data))


if __name__ == "__main__":
    main()
