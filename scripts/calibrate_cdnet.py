"""CLI for Loader #2: CDnet 2014 baseline p99 `pixel_threshold` calibration & optional static-camera RQ1 run.

Downloads ONLY individual ~28 MB baseline sequences (`highway`, `office`), NEVER the full 3.7 GB dataset.

Usage:
  # 1) Calibrate p99 pixel_threshold for BOTH Qwen2.5-VL and SmolVLM2 (CPU-fast, ~15s):
  python scripts/calibrate_cdnet.py --sequences highway office

  # 2) Run RQ1 on CDnet 2014 static-camera pairs using the calibrated threshold (Colab GPU):
  python scripts/calibrate_cdnet.py --sequences highway office --run-rq1 --model qwen25_vl_3b --max-rq1-pairs 15
"""

from __future__ import annotations

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import MODEL_PRESETS, RQ1Config
from src.datasets.cdnet2014 import (
    build_cdnet_frame_pairs,
    calibrate_cdnet_pixel_threshold,
    download_cdnet_sequence,
)
from src.diagnostics import run_all_checks
from src.masks import build_qwen25_grid_spec, build_smolvlm2_grid_spec
from src.plotting import generate_all_rq1_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate CDnet 2014 static-camera p99 pixel_threshold and optionally run RQ1.")
    parser.add_argument("--sequences", nargs="+", default=["highway", "office"], help="CDnet baseline sequence names.")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "cdnet2014")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "cdnet_calibration")
    parser.add_argument("--stride", type=int, default=1, help="Frame stride for static-camera threshold calibration.")
    parser.add_argument("--max-calib-pairs", type=int, default=150, help="Max pairs sampled per sequence for calibration.")
    parser.add_argument("--percentile", type=float, default=99.0, help="Static-patch percentile (default 99.0).")
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_PRESETS.keys()), default=["qwen25_vl_3b", "smolvlm2_2.2b"])
    # Optional RQ1 execution on CDnet pairs
    parser.add_argument("--run-rq1", action="store_true", help="Also run 3-pass RQ1 on CDnet static-camera pairs.")
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS.keys()), default="qwen25_vl_3b")
    parser.add_argument("--rq1-stride", type=int, default=5)
    parser.add_argument("--max-rq1-pairs", type=int, default=15, help="Max RQ1 pairs per sequence.")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    seq_dirs = [download_cdnet_sequence(seq, dest_root=args.data_root) for seq in args.sequences]

    calib_results: dict[str, dict] = {}
    for mkey in args.models:
        spec = MODEL_PRESETS[mkey]
        if spec.family == "qwen25_vl":
            grid = build_qwen25_grid_spec((1, spec.fixed_height // 14, spec.fixed_width // 14), 14, 2)
        else:
            grid = build_smolvlm2_grid_spec(spec.smolvlm_image_size, 14, 3)

        out_json = args.output_dir / f"cdnet_calibration_{mkey}.json"
        out_png = args.output_dir / f"cdnet_calibration_{mkey}.png"
        res = calibrate_cdnet_pixel_threshold(
            seq_dirs=seq_dirs,
            grid=grid,
            frame_stride=args.stride,
            max_pairs_per_seq=args.max_calib_pairs,
            percentile=args.percentile,
            output_json=out_json,
            output_plot=out_png,
        )
        calib_results[mkey] = res
        print("=" * 84)
        print(f"[CDnet2014 Calibration] {mkey} ({grid.llm_grid_h}x{grid.llm_grid_w} grid, stride={args.stride})")
        print(f"  Static patches evaluated     : {res['total_static_patches']:,}")
        print(f"  Motion patches evaluated     : {res['total_motion_patches']:,}")
        print(f"  Static patch_mean_l1 pcts    : {json.dumps(res['static_patch_mean_l1_percentiles'])}")
        print(f"  Motion patch_mean_l1 pcts    : {json.dumps(res['motion_patch_mean_l1_percentiles'])}")
        print(f"  Recommended p{args.percentile:g} threshold  : {res['recommended_pixel_threshold']} (RGB [0,255] mean L1)")
        print(f"  At tau: static FP={res['at_recommended_threshold']['static_false_positive_rate']}, motion recall={res['at_recommended_threshold']['motion_patch_recall']}")
        print(f"  Saved JSON : {out_json}")
        print(f"  Saved Plot : {out_png}")

    if args.run_rq1:
        from src.models import load_vlm_adapter
        from src.runner import RQ1Runner

        tau = calib_results[args.model]["recommended_pixel_threshold"]
        spec = MODEL_PRESETS[args.model]
        samples = build_cdnet_frame_pairs(
            seq_dirs=seq_dirs,
            frame_stride=args.rq1_stride,
            max_pairs_per_seq=args.max_rq1_pairs,
        )
        rq1_out = REPO_ROOT / "results"
        cfg = RQ1Config(
            model=spec,
            output_dir=rq1_out,
            debug_masks_dir=REPO_ROOT / "debug_masks" / "cdnet2014",
            run_name=f"rq1_cdnet2014_{args.model}",
            pixel_threshold=tau,
            max_new_tokens=24,
            save_debug_overlays=True,
            write_parquet=True,
            strict_assertions=True,
            device=args.device,
        )
        print(f"\n[CDnet2014 RQ1] Running {len(samples)} static-camera pairs with calibrated tau={tau}...")
        adapter = load_vlm_adapter(spec, device=cfg.device)
        runner = RQ1Runner(adapter=adapter, config=cfg)
        runner.run(samples, resume=True)
        plots_dir = rq1_out / f"plots_{cfg.run_name}"
        generate_all_rq1_plots([runner.jsonl_path], output_dir=plots_dir)
        run_all_checks(runner.jsonl_path, plot_output_path=plots_dir / "fig_d_per_token_and_layer0_vs_llm.png", verbose=True)


if __name__ == "__main__":
    main()
