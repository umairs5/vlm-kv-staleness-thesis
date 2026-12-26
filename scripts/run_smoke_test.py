"""CLI runner for the 5-pair synthetic RQ1 smoke test.

Usage examples:
  # 1) Full Colab L4 smoke test on Qwen2.5-VL-3B-Instruct (default):
  python scripts/run_smoke_test.py --model qwen25_vl_3b

  # 2) Full Colab L4 smoke test on SmolVLM2-2.2B-Instruct:
  python scripts/run_smoke_test.py --model smolvlm2_2.2b

  # 3) Fast local CPU visual mask alignment check (no 6GB weights needed):
  python scripts/run_smoke_test.py --model qwen25_vl_3b --masks-only
  python scripts/run_smoke_test.py --model smolvlm2_2.2b --masks-only
"""

from __future__ import annotations

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
from pathlib import Path
import sys

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import MODEL_PRESETS, RQ1Config
from src.masks import (
    build_qwen25_grid_spec,
    build_smolvlm2_grid_spec,
    compute_patch_change_mask,
    save_debug_mask_overlay,
)
from src.plotting import generate_all_rq1_plots
from src.synthetic import build_synthetic_smoke_pairs


def run_masks_only(model_key: str, debug_dir: Path, pixel_threshold: float, save_raw_dir: Path) -> None:
    """Generate the 5 synthetic pairs and save exact C/U alignment debug overlays without loading model weights."""
    spec = MODEL_PRESETS[model_key]
    samples = build_synthetic_smoke_pairs(save_dir=save_raw_dir)

    if spec.family == "qwen25_vl":
        grid_h = spec.fixed_height // 14
        grid_w = spec.fixed_width // 14
        grid = build_qwen25_grid_spec((1, grid_h, grid_w), patch_size=14, merge_size=2)
    elif spec.family == "smolvlm2":
        grid = build_smolvlm2_grid_spec(image_size=spec.smolvlm_image_size, patch_size=14, scale_factor=3)
    else:
        raise ValueError(f"Unknown model family: {spec.family}")

    print(
        f"[MASKS-ONLY] model={spec.model_id} | grid={grid.llm_grid_h}x{grid.llm_grid_w}={grid.num_tokens} tokens "
        f"| canvas={grid.resized_width}x{grid.resized_height} | cell={grid.cell_w}x{grid.cell_h}px"
    )
    for sample in samples:
        pm = compute_patch_change_mask(
            frame1=sample.frame1,
            frame2=sample.frame2,
            grid=grid,
            pixel_threshold=pixel_threshold,
        )
        if sample.is_identical_control:
            assert pm.num_direct == 0, f"Control {sample.pair_id} expected |C|=0, got {pm.num_direct}"
            assert float(pm.patch_max_l1.max()) == 0.0, "Control pair must have 0.0 max pixel L1 diff."
        out_png = debug_dir / f"{spec.family}_{sample.pair_id}.png"
        save_debug_mask_overlay(
            patch_mask=pm,
            output_path=out_png,
            pair_id=sample.pair_id,
            title_extra=f"qtype={sample.question_type}",
        )
        print(
            f"  saved {out_png} | |C|={pm.num_direct:3d}/{pm.num_tokens} "
            f"({100.0 * pm.changed_token_fraction:5.1f}% tokens, {100.0 * pm.changed_pixel_fraction:5.1f}% pixels)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-pair synthetic RQ1 smoke test.")
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_PRESETS.keys()),
        default="qwen25_vl_3b",
        help="Target frozen VLM preset.",
    )
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--debug-masks-dir", type=Path, default=REPO_ROOT / "debug_masks")
    parser.add_argument("--raw-images-dir", type=Path, default=REPO_ROOT / "data" / "synthetic_smoke")
    parser.add_argument("--pixel-threshold", type=float, default=0.0, help="RGB [0,255] threshold (0.0 = exact synthetic).")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing JSONL instead of resuming.")
    parser.add_argument(
        "--masks-only",
        action="store_true",
        help="Only generate synthetic pairs and debug_masks/ alignment overlays (CPU-fast, no model load).",
    )
    parser.add_argument("--device", type=str, default=None, help="Force device (e.g. cuda, cpu).")
    args = parser.parse_args()

    if args.masks_only:
        run_masks_only(
            model_key=args.model,
            debug_dir=args.debug_masks_dir,
            pixel_threshold=args.pixel_threshold,
            save_raw_dir=args.raw_images_dir,
        )
        return

    from src.models import load_vlm_adapter
    from src.runner import RQ1Runner

    spec = MODEL_PRESETS[args.model]
    cfg = RQ1Config(
        model=spec,
        output_dir=args.output_dir,
        debug_masks_dir=args.debug_masks_dir,
        run_name=f"rq1_smoke_{args.model}",
        pixel_threshold=args.pixel_threshold,
        max_new_tokens=args.max_new_tokens,
        save_debug_overlays=True,
        write_parquet=True,
        strict_assertions=True,
        device=args.device,
    )

    samples = build_synthetic_smoke_pairs(save_dir=args.raw_images_dir)
    print(f"Loading frozen VLM: {spec.model_id} (dtype={spec.dtype}, attn={spec.attn_implementation})")
    adapter = load_vlm_adapter(spec, device=cfg.device)
    print(
        f"Loaded on {adapter.device} | layers={adapter.num_layers} | "
        f"H_q={adapter.num_query_heads}, H_kv={adapter.num_kv_heads} | "
        f"LLM mask={adapter.llm_visual_attention_mask}"
    )

    runner = RQ1Runner(adapter=adapter, config=cfg)
    runner.run(samples, resume=not args.no_resume)

    plots_dir = args.output_dir / f"plots_{cfg.run_name}"
    plot_paths = generate_all_rq1_plots([runner.jsonl_path], output_dir=plots_dir)
    print("\nSmoke test complete! Artifacts:")
    print(f"  JSONL   : {runner.jsonl_path}")
    print(f"  Parquet : {runner.parquet_path}")
    print(f"  Masks   : {args.debug_masks_dir}")
    for name, path in plot_paths.items():
        print(f"  Plot[{name}]: {path}")


if __name__ == "__main__":
    main()
