"""CLI for Loader #3: Selective OVO-Bench Real-Time Visual Perception RQ1 runner.

NEVER downloads the full 44 GB / 144 GB archive:
  - Downloads only the 918 KB `ovo_bench_new.json` annotation file.
  - Streams only a bounded subset of matching Real-Time clips (`--max-videos`, `--max-download-mb`)
    from `src_videos.tar.partaa`, or reads from an existing local `--videos-dir`.

Usage:
  # Stream a focused 12-clip RT subset (<= 450 MB) and run RQ1 on Qwen2.5-VL-3B:
  python scripts/run_ovo_bench.py --model qwen25_vl_3b --stream-subset --max-videos 12 --max-download-mb 450 --pixel-threshold 4.5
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
from src.datasets.ovo_bench import (
    OVO_READOUT_TASKS,
    OVO_SPATIAL_TASKS,
    download_ovo_annotations,
    load_ovo_bench_pairs,
    stream_ovo_bench_subset,
)
from src.diagnostics import run_all_checks
from src.plotting import generate_all_rq1_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Run selective OVO-Bench Real-Time Visual Perception RQ1 evaluation.")
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS.keys()), default="qwen25_vl_3b")
    parser.add_argument("--videos-dir", type=Path, default=REPO_ROOT / "data" / "ovo_bench" / "videos")
    parser.add_argument("--annotations", type=Path, default=REPO_ROOT / "data" / "ovo_bench" / "ovo_bench_new.json")
    parser.add_argument("--tasks", nargs="+", default=[*OVO_READOUT_TASKS, *OVO_SPATIAL_TASKS])
    parser.add_argument("--stream-subset", action="store_true", help="Stream a bounded RT clip subset from HF tar stream.")
    parser.add_argument("--max-videos", type=int, default=12)
    parser.add_argument("--max-download-mb", type=float, default=450.0)
    parser.add_argument("--max-pairs", type=int, default=40)
    parser.add_argument("--frame-delta-sec", type=float, default=1.0)
    parser.add_argument(
        "--pixel-threshold",
        type=float,
        default=None,
        help="RGB [0,255] patch_mean_l1 threshold (auto-reads CDnet calibration JSON if omitted).",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--debug-masks-dir", type=Path, default=REPO_ROOT / "debug_masks" / "ovo_bench")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    download_ovo_annotations(args.annotations)
    if args.stream_subset:
        stream_ovo_bench_subset(
            videos_dir=args.videos_dir,
            annotations_path=args.annotations,
            tasks=args.tasks,
            max_videos=args.max_videos,
            max_download_mb=args.max_download_mb,
        )

    tau = args.pixel_threshold
    if tau is None:
        calib_file = args.output_dir / "cdnet_calibration" / f"cdnet_calibration_{args.model}.json"
        if calib_file.exists():
            tau = float(json.loads(calib_file.read_text(encoding="utf-8"))["recommended_pixel_threshold"])
            print(f"[OVO-Bench] Loaded CDnet calibrated pixel_threshold={tau} from {calib_file}")
        else:
            tau = 4.0
            print(f"[OVO-Bench] Calibration file not found; defaulting pixel_threshold={tau} (run scripts/calibrate_cdnet.py first).")

    samples = load_ovo_bench_pairs(
        videos_dir=args.videos_dir,
        annotations_path=args.annotations,
        tasks=args.tasks,
        frame_delta_sec=args.frame_delta_sec,
        max_pairs=args.max_pairs,
    )
    print(f"[OVO-Bench] Loaded {len(samples)} Real-Time frame pairs.")

    from src.models import load_vlm_adapter
    from src.runner import RQ1Runner

    spec = MODEL_PRESETS[args.model]
    cfg = RQ1Config(
        model=spec,
        output_dir=args.output_dir,
        debug_masks_dir=args.debug_masks_dir,
        run_name=f"rq1_ovo_bench_rt_{args.model}",
        pixel_threshold=tau,
        max_new_tokens=args.max_new_tokens,
        save_debug_overlays=args.save_overlays,
        write_parquet=True,
        strict_assertions=True,
        device=args.device,
    )
    adapter = load_vlm_adapter(spec, device=cfg.device)
    runner = RQ1Runner(adapter=adapter, config=cfg)
    runner.run(samples, resume=not args.no_resume)

    plots_dir = args.output_dir / f"plots_{cfg.run_name}"
    generate_all_rq1_plots([runner.jsonl_path], output_dir=plots_dir)
    run_all_checks(runner.jsonl_path, plot_output_path=plots_dir / "fig_d_per_token_and_layer0_vs_llm.png", verbose=True)


if __name__ == "__main__":
    main()
