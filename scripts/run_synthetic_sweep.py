"""CLI runner for Loader #1: Controlled Synthetic Area (5-60%) x Position (TL/C/BR) Sweep.

Usage:
  # Fast CPU overlay & mask verification (saves 15 unique area x position overlays):
  python scripts/run_synthetic_sweep.py --model qwen25_vl_3b --masks-only

  # Full 48-pair sweep on Colab T4/L4 GPU:
  python scripts/run_synthetic_sweep.py --model qwen25_vl_3b
  python scripts/run_synthetic_sweep.py --model smolvlm2_2.2b
"""

from __future__ import annotations

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import MODEL_PRESETS, RQ1Config
from src.datasets.synthetic_sweep import (
    SWEEP_AREAS_PCT,
    SWEEP_POSITIONS,
    build_synthetic_area_position_sweep,
)
from src.diagnostics import run_all_checks
from src.masks import (
    build_qwen25_grid_spec,
    build_smolvlm2_grid_spec,
    compute_patch_change_mask,
    save_debug_mask_overlay,
)
from src.plotting import generate_all_rq1_plots


def run_masks_only(model_key: str, debug_dir: Path, raw_dir: Path) -> None:
    spec = MODEL_PRESETS[model_key]
    samples = build_synthetic_area_position_sweep(save_dir=raw_dir)
    if spec.family == "qwen25_vl":
        grid = build_qwen25_grid_spec((1, spec.fixed_height // 14, spec.fixed_width // 14), 14, 2)
    else:
        grid = build_smolvlm2_grid_spec(spec.smolvlm_image_size, 14, 3)

    seen_geom: set[tuple[int, str]] = set()
    print(f"[SWEEP MASKS-ONLY] {spec.model_id} | {len(samples)} total pairs | grid={grid.llm_grid_h}x{grid.llm_grid_w}={grid.num_tokens}")
    for s in samples:
        key = (int(round(s.expected_change_pct or 0)), str(s.metadata.get("edit_position", "none")))
        if key in seen_geom:
            continue
        seen_geom.add(key)
        pm = compute_patch_change_mask(s.frame1, s.frame2, grid=grid, pixel_threshold=0.0)
        out_png = debug_dir / f"sweep_{spec.family}_a{key[0]:02d}_{key[1]}.png"
        save_debug_mask_overlay(
            pm,
            out_png,
            pair_id=f"a{key[0]:02d}_{key[1]}",
            title_extra=f"downstream_U={100.0 * s.metadata.get('downstream_u_fraction', 0.0):.0f}%",
        )
        print(
            f"  a={key[0]:2d}% pos={key[1]:12s} | |C|={pm.num_direct:3d}/{pm.num_tokens} "
            f"({100.0 * pm.changed_token_fraction:5.1f}%) | downstream_U={100.0 * s.metadata.get('downstream_u_fraction', 0.0):5.1f}%"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RQ1 controlled synthetic area x position sweep.")
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS.keys()), default="qwen25_vl_3b")
    parser.add_argument("--areas", nargs="+", type=int, default=list(SWEEP_AREAS_PCT))
    parser.add_argument("--positions", nargs="+", default=list(SWEEP_POSITIONS))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--debug-masks-dir", type=Path, default=REPO_ROOT / "debug_masks" / "synthetic_sweep")
    parser.add_argument("--raw-images-dir", type=Path, default=REPO_ROOT / "data" / "synthetic_sweep")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--save-all-overlays", action="store_true", help="Save overlay for every pair (default: masks-only saves 1 per geometry).")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--masks-only", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.masks_only:
        run_masks_only(args.model, args.debug_masks_dir, args.raw_images_dir)
        return

    from src.models import load_vlm_adapter
    from src.runner import RQ1Runner

    spec = MODEL_PRESETS[args.model]
    cfg = RQ1Config(
        model=spec,
        output_dir=args.output_dir,
        debug_masks_dir=args.debug_masks_dir,
        run_name=f"rq1_synthetic_sweep_{args.model}",
        pixel_threshold=0.0,
        max_new_tokens=args.max_new_tokens,
        save_debug_overlays=args.save_all_overlays,
        write_parquet=True,
        strict_assertions=True,
        device=args.device,
    )

    samples = build_synthetic_area_position_sweep(
        areas_pct=args.areas,
        positions=args.positions,
        include_controls=True,
        save_dir=args.raw_images_dir,
    )
    print(f"Prepared {len(samples)} synthetic sweep pairs | Loading {spec.model_id}...")
    adapter = load_vlm_adapter(spec, device=cfg.device)
    runner = RQ1Runner(adapter=adapter, config=cfg)
    runner.run(samples, resume=not args.no_resume)

    plots_dir = args.output_dir / f"plots_{cfg.run_name}"
    plot_paths = generate_all_rq1_plots([runner.jsonl_path], output_dir=plots_dir)
    diag = run_all_checks(
        runner.jsonl_path,
        plot_output_path=plots_dir / "fig_d_per_token_and_layer0_vs_llm.png",
        verbose=True,
    )
    print("\nSynthetic sweep complete!")
    print(f"  JSONL   : {runner.jsonl_path}")
    print(f"  Parquet : {runner.parquet_path}")
    for name, p in {**plot_paths, "per_token_and_layer0_vs_llm": diag["plot_path"]}.items():
        print(f"  Plot[{name}]: {p}")


if __name__ == "__main__":
    main()
