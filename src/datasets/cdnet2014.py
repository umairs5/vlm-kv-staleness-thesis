"""Loader #2: CDnet 2014 static-camera clip loader and p99 `pixel_threshold` calibration.

Downloads ONLY individual ~28 MB baseline sequences (NEVER the full 3.7 GB archive):
  - `highway` (~27.8 MB) and `office` (~29.5 MB) from Hugging Face mirror
    `haiduonghuynhle/changedetection-2012-highway` (CDnet 2012 & 2014 `baseline/` sequences are identical).
  - Also supports any manually downloaded local CDnet 2014 sequence directory
    (e.g., `baseline/pedestrians`, `baseline/PETS2006`) containing `input/`, `groundtruth/`, `temporalROI.txt`.

CDnet 2014 ground-truth pixel labels:
  - 0   : Static background
  - 50  : Hard shadow
  - 85  : Outside region of interest (ROI)
  - 170 : Unknown motion (boundaries / blur)
  - 255 : Motion (true foreground)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from ..masks import TokenGridSpec, compute_patch_change_mask
from ..runner import FramePairSample


CDNET_STATIC = 0
CDNET_HARD_SHADOW = 50
CDNET_OUTSIDE_ROI = 85
CDNET_UNKNOWN_MOTION = 170
CDNET_MOTION = 255

# Individual sequence zip URLs (~28 MB each — avoids the 3.7 GB full dataset2014.zip)
CDNET_INDIVIDUAL_URLS: dict[str, str] = {
    "highway": "https://huggingface.co/datasets/haiduonghuynhle/changedetection-2012-highway/resolve/main/highway.zip",
    "office": "https://huggingface.co/datasets/haiduonghuynhle/changedetection-2012-highway/resolve/main/office.zip",
    "peopleInShade": "https://huggingface.co/datasets/haiduonghuynhle/changedetection-2012-highway/resolve/main/peopleInShade.zip",
}

_SEQUENCE_QUESTIONS: dict[str, list[tuple[str, str]]] = {
    "highway": [
        ("readout", "Are there cars currently visible on the highway road? Answer yes or no."),
        ("spatial", "Which side of the image has more visible vehicles, the left half or the right half? Answer concisely."),
        ("readout", "What is the main color of the vehicle closest to the bottom of the frame? Answer concisely."),
    ],
    "office": [
        ("readout", "Is a person currently visible inside the office room? Answer yes or no."),
        ("spatial", "Is the person standing to the left or to the right of the desk/monitor? Answer concisely."),
        ("readout", "What color shirt or top is the person wearing? Answer concisely."),
    ],
    "default": [
        ("readout", "Is there any moving person or vehicle visible in the scene? Answer yes or no."),
        ("spatial", "In which half of the image (left or right) is the main foreground subject located? Answer concisely."),
    ],
}


def _find_sequence_root(base_dir: Path) -> Path:
    """Locate the directory containing both `input/` and `groundtruth/` inside an extracted archive."""
    if (base_dir / "input").is_dir() and (base_dir / "groundtruth").is_dir():
        return base_dir
    for child in sorted(base_dir.rglob("input")):
        if child.is_dir() and (child.parent / "groundtruth").is_dir():
            return child.parent
    raise FileNotFoundError(f"Could not locate CDnet `input/` and `groundtruth/` under {base_dir}")


def download_cdnet_sequence(
    sequence: str = "highway",
    dest_root: str | Path = Path("data") / "cdnet2014",
    custom_url: Optional[str] = None,
) -> Path:
    """Download and extract a single CDnet 2014 baseline sequence (~28 MB), skipping if already present."""
    dest = Path(dest_root)
    seq_dir = dest / sequence
    if seq_dir.exists():
        try:
            return _find_sequence_root(seq_dir)
        except FileNotFoundError:
            pass

    url = custom_url or CDNET_INDIVIDUAL_URLS.get(sequence)
    if url is None:
        raise ValueError(
            f"No built-in single-sequence URL for '{sequence}'. "
            f"Built-in sequences: {sorted(CDNET_INDIVIDUAL_URLS)}. "
            f"Otherwise place an extracted CDnet sequence folder at {seq_dir} or pass `custom_url`."
        )

    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / f"{sequence}.zip"
    if not zip_path.exists():
        print(f"[CDnet2014] Downloading individual sequence '{sequence}' from {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": "vlm-kv-staleness-thesis/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, zip_path.open("wb") as fh:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        print(f"[CDnet2014] Downloaded {zip_path.stat().st_size / 1e6:.2f} MB -> {zip_path}")

    extract_dir = dest / sequence
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    root = _find_sequence_root(extract_dir)
    print(f"[CDnet2014] Ready: {root}")
    return root


def _read_temporal_roi(seq_root: Path) -> tuple[int, int]:
    """Read 1-indexed `(start_frame, end_frame)` from `temporalROI.txt`."""
    roi_file = seq_root / "temporalROI.txt"
    if not roi_file.exists():
        # Fall back to all available frames
        in_files = sorted((seq_root / "input").glob("in*.jpg"))
        return 1, len(in_files)
    parts = roi_file.read_text(encoding="utf-8").strip().split()
    return int(parts[0]), int(parts[1])


def _frame_and_gt_paths(seq_root: Path, frame_idx: int) -> tuple[Path, Path]:
    in_path = seq_root / "input" / f"in{frame_idx:06d}.jpg"
    gt_path = seq_root / "groundtruth" / f"gt{frame_idx:06d}.png"
    if not gt_path.exists():
        gt_bmp = seq_root / "groundtruth" / f"gt{frame_idx:06d}.bmp"
        if gt_bmp.exists():
            gt_path = gt_bmp
    return in_path, gt_path


def _resize_gt_to_grid(gt_img: Image.Image, grid: TokenGridSpec) -> np.ndarray:
    """Resize single-channel CDnet groundtruth mask with NEAREST to preserve exact label integers."""
    gray = gt_img.convert("L")
    if gray.size != (grid.resized_width, grid.resized_height):
        gray = gray.resize((grid.resized_width, grid.resized_height), resample=Image.Resampling.NEAREST)
    return np.asarray(gray, dtype=np.uint8)


def _patch_gt_flags(gt1: np.ndarray, gt2: np.ndarray, grid: TokenGridSpec) -> tuple[np.ndarray, np.ndarray]:
    """Classify each visual token patch on `grid` using CDnet 2014 GT labels.

    Returns:
        strictly_static: bool[N_vis] — True iff 100% of pixels in patch have gt1 == 0 AND gt2 == 0.
        has_true_motion: bool[N_vis] — True iff any pixel in patch has gt1 == 255 OR gt2 == 255.
    """
    cov_h = grid.llm_grid_h * grid.cell_h
    cov_w = grid.llm_grid_w * grid.cell_w

    g1 = gt1[:cov_h, :cov_w].reshape(grid.llm_grid_h, grid.cell_h, grid.llm_grid_w, grid.cell_w).transpose(0, 2, 1, 3)
    g2 = gt2[:cov_h, :cov_w].reshape(grid.llm_grid_h, grid.cell_h, grid.llm_grid_w, grid.cell_w).transpose(0, 2, 1, 3)

    strictly_static = ((g1 == CDNET_STATIC) & (g2 == CDNET_STATIC)).all(axis=(2, 3)).reshape(-1)
    has_true_motion = ((g1 == CDNET_MOTION) | (g2 == CDNET_MOTION)).any(axis=(2, 3)).reshape(-1)
    return strictly_static, has_true_motion


def calibrate_cdnet_pixel_threshold(
    seq_dirs: Sequence[str | Path],
    grid: TokenGridSpec,
    frame_stride: int = 1,
    max_pairs_per_seq: int = 150,
    percentile: float = 99.0,
    output_json: Optional[str | Path] = None,
    output_plot: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Calibrate `pixel_threshold` (RGB [0,255] patch_mean_l1) as the p99 of strictly static CDnet patches.

    Also computes true-motion patch statistics and separation quality at the calibrated threshold.
    """
    static_mean_l1_list: list[np.ndarray] = []
    static_max_l1_list: list[np.ndarray] = []
    motion_mean_l1_list: list[np.ndarray] = []
    per_seq_stats: list[dict[str, Any]] = []

    for sdir in seq_dirs:
        seq_root = _find_sequence_root(Path(sdir))
        roi_start, roi_end = _read_temporal_roi(seq_root)
        # Uniformly sample pairs across [roi_start + stride, roi_end]
        candidate_ts = list(range(roi_start + frame_stride, roi_end + 1))
        if not candidate_ts:
            continue
        if len(candidate_ts) > max_pairs_per_seq:
            idxs = np.linspace(0, len(candidate_ts) - 1, max_pairs_per_seq, dtype=int)
            candidate_ts = [candidate_ts[i] for i in idxs]

        seq_static_vals: list[np.ndarray] = []
        seq_motion_vals: list[np.ndarray] = []
        used_pairs = 0

        for t in candidate_ts:
            in1, gt1_p = _frame_and_gt_paths(seq_root, t - frame_stride)
            in2, gt2_p = _frame_and_gt_paths(seq_root, t)
            if not (in1.exists() and in2.exists() and gt1_p.exists() and gt2_p.exists()):
                continue
            with Image.open(in1) as f1, Image.open(in2) as f2, Image.open(gt1_p) as g1, Image.open(gt2_p) as g2:
                pm = compute_patch_change_mask(f1, f2, grid=grid, pixel_threshold=0.0)
                gt1_arr = _resize_gt_to_grid(g1, grid)
                gt2_arr = _resize_gt_to_grid(g2, grid)

            is_static, is_motion = _patch_gt_flags(gt1_arr, gt2_arr, grid)
            if is_static.any():
                seq_static_vals.append(pm.patch_mean_l1[is_static])
                static_mean_l1_list.append(pm.patch_mean_l1[is_static])
                static_max_l1_list.append(pm.patch_max_l1[is_static])
            if is_motion.any():
                seq_motion_vals.append(pm.patch_mean_l1[is_motion])
                motion_mean_l1_list.append(pm.patch_mean_l1[is_motion])
            used_pairs += 1

        s_cat = np.concatenate(seq_static_vals) if seq_static_vals else np.array([], dtype=np.float32)
        m_cat = np.concatenate(seq_motion_vals) if seq_motion_vals else np.array([], dtype=np.float32)
        per_seq_stats.append(
            {
                "sequence": seq_root.name,
                "temporal_roi": [roi_start, roi_end],
                "pairs_sampled": used_pairs,
                "static_patches": int(s_cat.size),
                "motion_patches": int(m_cat.size),
                "static_p99_mean_l1": float(np.percentile(s_cat, percentile)) if s_cat.size else None,
                "motion_p50_mean_l1": float(np.percentile(m_cat, 50.0)) if m_cat.size else None,
            }
        )

    if not static_mean_l1_list:
        raise RuntimeError("No strictly static CDnet patches found; check sequence directories.")

    all_static = np.concatenate(static_mean_l1_list)
    all_static_max = np.concatenate(static_max_l1_list)
    all_motion = np.concatenate(motion_mean_l1_list) if motion_mean_l1_list else np.array([], dtype=np.float32)

    recommended_tau = float(np.percentile(all_static, percentile))
    static_fp_rate = float((all_static > recommended_tau).mean())
    motion_recall = float((all_motion > recommended_tau).mean()) if all_motion.size else None

    result: dict[str, Any] = {
        "model_family": grid.model_family,
        "grid": {
            "resized_height": grid.resized_height,
            "resized_width": grid.resized_width,
            "llm_grid_h": grid.llm_grid_h,
            "llm_grid_w": grid.llm_grid_w,
            "cell_h": grid.cell_h,
            "cell_w": grid.cell_w,
        },
        "pixel_scale": "RGB_0_255",
        "frame_stride": frame_stride,
        "calibration_percentile": percentile,
        "recommended_pixel_threshold": round(recommended_tau, 4),
        "total_static_patches": int(all_static.size),
        "total_motion_patches": int(all_motion.size),
        "static_patch_mean_l1_percentiles": {
            "p50": round(float(np.percentile(all_static, 50.0)), 4),
            "p90": round(float(np.percentile(all_static, 90.0)), 4),
            "p95": round(float(np.percentile(all_static, 95.0)), 4),
            "p99": round(float(np.percentile(all_static, 99.0)), 4),
            "p99_5": round(float(np.percentile(all_static, 99.5)), 4),
            "p99_9": round(float(np.percentile(all_static, 99.9)), 4),
            "max": round(float(all_static.max()), 4),
        },
        "static_patch_max_l1_p99": round(float(np.percentile(all_static_max, 99.0)), 4),
        "motion_patch_mean_l1_percentiles": (
            {
                "p10": round(float(np.percentile(all_motion, 10.0)), 4),
                "p25": round(float(np.percentile(all_motion, 25.0)), 4),
                "p50": round(float(np.percentile(all_motion, 50.0)), 4),
                "p90": round(float(np.percentile(all_motion, 90.0)), 4),
            }
            if all_motion.size
            else None
        ),
        "at_recommended_threshold": {
            "static_false_positive_rate": round(static_fp_rate, 4),
            "motion_patch_recall": None if motion_recall is None else round(motion_recall, 4),
        },
        "sequences": per_seq_stats,
    }

    if output_json is not None:
        out_j = Path(output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(result, indent=2), encoding="utf-8")

    if output_plot is not None:
        out_p = Path(output_plot)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=140)
        xmax = float(max(np.percentile(all_static, 99.8) * 2.5, recommended_tau * 3.0, 15.0))
        if all_motion.size:
            xmax = float(min(max(xmax, np.percentile(all_motion, 90.0)), 80.0))
        bins = np.linspace(0.0, xmax, 70)
        ax.hist(np.clip(all_static, 0, xmax), bins=bins, density=True, alpha=0.65, color="#2563eb", label=f"GT Static patches (n={all_static.size:,})")
        if all_motion.size:
            ax.hist(np.clip(all_motion, 0, xmax), bins=bins, density=True, alpha=0.50, color="#dc2626", label=f"GT Motion patches (n={all_motion.size:,})")
        ax.axvline(
            recommended_tau,
            color="#111827",
            linestyle="--",
            linewidth=1.8,
            label=f"Calibrated p{percentile:g} threshold = {recommended_tau:.2f}",
        )
        ax.set_xlabel("Patch Mean L1 RGB Difference ([0, 255] scale)")
        ax.set_ylabel("Density")
        ax.set_title(
            f"CDnet 2014 Static-Camera Threshold Calibration ({grid.model_family}, "
            f"{grid.llm_grid_h}x{grid.llm_grid_w} grid, stride={frame_stride})"
        )
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out_p, bbox_inches="tight")
        plt.close(fig)

    return result


def build_cdnet_frame_pairs(
    seq_dirs: Sequence[str | Path],
    frame_stride: int = 5,
    max_pairs_per_seq: int = 20,
    min_gt_motion_fraction: float = 0.005,
) -> list[FramePairSample]:
    """Build real static-camera `FramePairSample` items from CDnet 2014 sequences."""
    samples: list[FramePairSample] = []

    for sdir in seq_dirs:
        seq_root = _find_sequence_root(Path(sdir))
        seq_name = seq_root.name
        roi_start, roi_end = _read_temporal_roi(seq_root)
        q_pool = _SEQUENCE_QUESTIONS.get(seq_name, _SEQUENCE_QUESTIONS["default"])

        # Candidate timestamps spaced through temporal ROI
        candidates = list(range(roi_start + frame_stride, roi_end + 1, max(1, frame_stride)))
        if len(candidates) > max_pairs_per_seq * 3:
            idxs = np.linspace(0, len(candidates) - 1, max_pairs_per_seq * 3, dtype=int)
            candidates = [candidates[i] for i in idxs]

        added = 0
        for t in candidates:
            if added >= max_pairs_per_seq:
                break
            in1, gt1_p = _frame_and_gt_paths(seq_root, t - frame_stride)
            in2, gt2_p = _frame_and_gt_paths(seq_root, t)
            if not (in1.exists() and in2.exists() and gt1_p.exists() and gt2_p.exists()):
                continue

            with Image.open(gt2_p) as g2:
                gt2_arr = np.asarray(g2.convert("L"), dtype=np.uint8)
            gt_motion_frac = float((gt2_arr == CDNET_MOTION).mean())
            if gt_motion_frac < min_gt_motion_fraction:
                continue

            f1 = Image.open(in1).convert("RGB")
            f2 = Image.open(in2).convert("RGB")
            qtype, qtext = q_pool[added % len(q_pool)]

            samples.append(
                FramePairSample(
                    pair_id=f"cdnet_{seq_name}_t{t:06d}_s{frame_stride}",
                    frame1=f1,
                    frame2=f2,
                    question=qtext,
                    question_type=qtype,
                    dataset=f"cdnet2014_{seq_name}",
                    expected_change_pct=round(100.0 * gt_motion_frac, 2),
                    is_identical_control=False,
                    metadata={
                        "sequence": seq_name,
                        "frame1_idx": t - frame_stride,
                        "frame2_idx": t,
                        "frame_stride": frame_stride,
                        "gt_motion_pixel_fraction": round(gt_motion_frac, 5),
                        "camera_motion": "static",
                    },
                )
            )
            added += 1

    return samples
