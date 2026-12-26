"""Unit tests for all three RQ1 dataset loaders (synthetic sweep, CDnet 2014, OVO-Bench)."""

from __future__ import annotations

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

try:
    import pyarrow  # noqa: F401
except Exception:
    pass

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.cdnet2014 import (
    CDNET_HARD_SHADOW,
    CDNET_MOTION,
    CDNET_OUTSIDE_ROI,
    CDNET_STATIC,
    CDNET_UNKNOWN_MOTION,
    build_cdnet_frame_pairs,
    calibrate_cdnet_pixel_threshold,
)
from src.datasets.ovo_bench import (
    OVO_READOUT_TASKS,
    OVO_SPATIAL_TASKS,
    filter_rt_annotations,
    format_ovo_mcq_prompt,
)
from src.datasets.synthetic_sweep import (
    AREA_TO_CELL_DIMS,
    SWEEP_AREAS_PCT,
    SWEEP_POSITIONS,
    build_synthetic_area_position_sweep,
)
from src.masks import build_qwen25_grid_spec, compute_patch_change_mask


def test_synthetic_area_position_sweep_geometry():
    samples = build_synthetic_area_position_sweep()
    # 3 controls + 5 areas * 3 positions * 3 question subtypes = 48
    assert len(samples) == 48

    qwen_grid = build_qwen25_grid_spec((1, 32, 32), patch_size=14, merge_size=2)
    controls = [s for s in samples if s.is_identical_control]
    assert len(controls) == 3
    for c in controls:
        pm = compute_patch_change_mask(c.frame1, c.frame2, qwen_grid, pixel_threshold=0.0)
        assert pm.num_direct == 0

    # Verify exact cell counts for every (area, position) and strict causal-exposure ordering
    downstream_by_area: dict[int, dict[str, float]] = {a: {} for a in SWEEP_AREAS_PCT}
    for s in samples:
        if s.is_identical_control:
            continue
        area = int(round(s.expected_change_pct))
        pos = s.metadata["edit_position"]
        expected_cells = AREA_TO_CELL_DIMS[area][0] * AREA_TO_CELL_DIMS[area][1]
        pm = compute_patch_change_mask(s.frame1, s.frame2, qwen_grid, pixel_threshold=0.0)
        assert pm.num_direct == expected_cells, (
            f"{s.pair_id}: expected |C|={expected_cells}, got {pm.num_direct}"
        )
        downstream_by_area[area][pos] = float(s.metadata["downstream_u_fraction"])

    for area, pos_map in downstream_by_area.items():
        assert set(pos_map.keys()) == set(SWEEP_POSITIONS)
        assert pos_map["top_left"] > pos_map["center"] > pos_map["bottom_right"], (
            f"Area {area}% causal ordering violated: {pos_map}"
        )


def test_cdnet2014_calibration_and_pair_loader(tmp_path: Path):
    """Verify CDnet 2014 GT mask filtering (0=static, 50/85/170/255 excluded) and p99 calibration."""
    seq = tmp_path / "highway"
    (seq / "input").mkdir(parents=True)
    (seq / "groundtruth").mkdir(parents=True)
    (seq / "temporalROI.txt").write_text("1 6\n", encoding="utf-8")

    rng = np.random.default_rng(123)
    base_bg = np.full((112, 112, 3), 120, dtype=np.uint8)

    for t in range(1, 7):
        # Small Gaussian compression noise (~2.0 RGB L1) on static background
        noise = rng.integers(-2, 3, size=(112, 112, 3), dtype=np.int16)
        frame = np.clip(base_bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        gt = np.full((112, 112), CDNET_STATIC, dtype=np.uint8)

        # Put moving foreground object (GT=255) in top-left 28x28 cell (bright white on even frames)
        if t % 2 == 0:
            frame[0:28, 0:28, :] = 240
        gt[0:28, 0:28] = CDNET_MOTION
        # Put shadow (50), outside ROI (85), unknown (170) in other cells — must be excluded from static stats!
        gt[28:56, 0:28] = CDNET_HARD_SHADOW
        gt[56:84, 0:28] = CDNET_OUTSIDE_ROI
        gt[84:112, 0:28] = CDNET_UNKNOWN_MOTION
        frame[28:56, 0:28, :] = 200 if t % 2 == 0 else 50  # Large change in shadow cell; must NOT inflate static p99!

        Image.fromarray(frame).save(seq / "input" / f"in{t:06d}.jpg", quality=98)
        Image.fromarray(gt).save(seq / "groundtruth" / f"gt{t:06d}.png")

    grid = build_qwen25_grid_spec((1, 8, 8), patch_size=14, merge_size=2)  # 4x4=16 tokens on 112x112
    res = calibrate_cdnet_pixel_threshold(
        seq_dirs=[seq],
        grid=grid,
        frame_stride=1,
        max_pairs_per_seq=10,
        percentile=99.0,
        output_json=tmp_path / "calib.json",
        output_plot=tmp_path / "calib.png",
    )
    # Static background only had ±2 jitter (+ mild JPEG noise), while shadow cell had 150 diff;
    # so calibrated p99 must be small (< 5.0), proving shadow/motion cells were cleanly excluded!
    assert 0.0 < res["recommended_pixel_threshold"] < 5.0
    assert res["at_recommended_threshold"]["motion_patch_recall"] == 1.0
    assert (tmp_path / "calib.json").exists()
    assert (tmp_path / "calib.png").exists()

    pairs = build_cdnet_frame_pairs([seq], frame_stride=1, max_pairs_per_seq=3)
    assert len(pairs) == 3
    assert all(p.metadata["camera_motion"] == "static" for p in pairs)


def test_ovo_bench_filtering_and_prompt(tmp_path: Path):
    mock_ann = [
        {
            "id": 1,
            "task": "OCR",
            "video": "AutoEvalMetaData/clip1.mp4",
            "realtime": 12,
            "question": "What text is shown?",
            "options": ["STOP", "GO", "WAIT", "EXIT"],
            "answer": "STOP",
            "gt": 0,
        },
        {
            "id": 2,
            "task": "STU",
            "video": "Ego4D/clip2.mp4",
            "realtime": 25,
            "question": "Where is the cup?",
            "options": ["Left", "Right"],
            "answer": "Left",
            "gt": 0,
        },
        {
            "id": 3,
            "task": "EPM",  # Backward tracing — must be filtered out of RT tasks!
            "video": "Ego4D/clip3.mp4",
            "realtime": 40,
            "question": "Earlier event?",
            "options": ["Yes", "No"],
            "answer": "Yes",
            "gt": 0,
        },
    ]
    tmp_path.mkdir(parents=True, exist_ok=True)
    ann_path = tmp_path / "ovo.json"
    ann_path.write_text(json.dumps(mock_ann), encoding="utf-8")

    filtered = filter_rt_annotations(ann_path, tasks=(*OVO_READOUT_TASKS, *OVO_SPATIAL_TASKS))
    assert [e["id"] for e in filtered] == [1, 2]

    prompt = format_ovo_mcq_prompt(mock_ann[0]["question"], mock_ann[0]["options"])
    assert "A. STOP" in prompt and "D. EXIT" in prompt


if __name__ == "__main__":
    import traceback

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tests = [
            ("test_synthetic_area_position_sweep_geometry", lambda: test_synthetic_area_position_sweep_geometry()),
            ("test_cdnet2014_calibration_and_pair_loader", lambda: test_cdnet2014_calibration_and_pair_loader(root / "cdnet")),
            ("test_ovo_bench_filtering_and_prompt", lambda: test_ovo_bench_filtering_and_prompt(root / "ovo")),
        ]
        failed = 0
        for name, fn in tests:
            try:
                fn()
                print(f"[PASS] {name}", flush=True)
            except BaseException as exc:
                failed += 1
                print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc(file=sys.stdout)
        if failed:
            raise SystemExit(1)
        print(f"\nAll {len(tests)} dataset tests passed!", flush=True)
