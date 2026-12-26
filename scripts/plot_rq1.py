"""CLI to generate RQ1 figures from one or more results JSONL files.

Usage:
  python scripts/plot_rq1.py --jsonl results/rq1_smoke_qwen25_vl_3b.jsonl --out results/plots
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.plotting import generate_all_rq1_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RQ1 plots from JSONL results.")
    parser.add_argument("--jsonl", nargs="+", required=True, type=Path, help="One or more RQ1 JSONL log files.")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "plots", help="Output directory for PNGs.")
    args = parser.parse_args()

    paths = generate_all_rq1_plots(args.jsonl, output_dir=args.out)
    for name, p in paths.items():
        print(f"[PLOT] {name}: {p}")


if __name__ == "__main__":
    main()
