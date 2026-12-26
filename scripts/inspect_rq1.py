"""CLI to print RQ1 Diagnostic Checks 1-3 on any results JSONL file.

Usage:
  python scripts/inspect_rq1.py --jsonl results/rq1_smoke_qwen25_vl_3b.jsonl
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.diagnostics import run_all_checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RQ1 diagnostic checks 1-3 on a results JSONL file.")
    parser.add_argument("--jsonl", required=True, type=Path, help="Path to RQ1 results JSONL.")
    parser.add_argument(
        "--plot-out",
        type=Path,
        default=None,
        help="Optional output PNG path for Figure (d) per-token drift & Layer-0 vs LLM growth.",
    )
    args = parser.parse_args()

    out_plot = args.plot_out
    if out_plot is None:
        out_plot = args.jsonl.parent / f"plots_{args.jsonl.stem}" / "fig_d_per_token_and_layer0_vs_llm.png"

    res = run_all_checks(args.jsonl, plot_output_path=out_plot, verbose=True)
    if res["plot_path"] is not None:
        print(f"\n[PLOT] Saved Figure (d): {res['plot_path']}")


if __name__ == "__main__":
    main()
