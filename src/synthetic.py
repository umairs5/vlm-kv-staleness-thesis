"""Deterministic 5-pair synthetic smoke test dataset for RQ1 verification.

All frames are rendered on a 448x448 RGB canvas (16x16 grid of 28x28 Qwen2.5-VL merged patches),
with edited regions aligned to 28px patch multiples so expected changed-area fractions are exact:
  0. syn_00_identical_control      :  0.0% changed (0 / 256 patches)   — readout (identical control)
  1. syn_01_change_05pct_readout   : ~4.7% changed (12 / 256 patches)  — readout (edit on queried object)
  2. syn_02_change_05pct_bg_readout: ~4.7% changed (12 / 256 patches)  — readout (edit in distant corner)
  3. syn_03_change_20pct_spatial   : ~19.1% changed (49 / 256 patches) — spatial (relative position shift)
  4. syn_04_change_40pct_spatial   : ~40.6% changed (104 / 256 patches)— spatial (large right-half edit)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw

from .runner import FramePairSample


CELL = 28  # Qwen2.5-VL merged token cell size (14 * 2)
CANVAS = 16 * CELL  # 448x448 -> 16x16 = 256 visual tokens


def _draw_base_scene() -> Image.Image:
    """Create a clean, structured, high-contrast tabletop-style synthetic scene (448x448)."""
    img = Image.new("RGB", (CANVAS, CANVAS), color=(238, 240, 244))
    draw = ImageDraw.Draw(img)

    # Subtle background floor/table bands so every patch has clear visual structure
    draw.rectangle([0, 0, CANVAS - 1, CANVAS // 2 - 1], fill=(232, 238, 246))
    draw.rectangle([0, CANVAS // 2, CANVAS - 1, CANVAS - 1], fill=(224, 218, 208))
    draw.line([0, CANVAS // 2, CANVAS - 1, CANVAS // 2], fill=(140, 145, 155), width=3)
    draw.line([CANVAS // 2, 0, CANVAS // 2, CANVAS - 1], fill=(180, 184, 192), width=2)

    # Top-left object: Red circle inside cells (1..4, 1..4) -> pixels [28, 112]
    draw.ellipse([36, 36, 104, 104], fill=(215, 45, 45), outline=(120, 20, 20), width=4)

    # Top-right object: Blue triangle inside [308, 420] x [28, 140]
    draw.polygon([(364, 38), (318, 130), (410, 130)], fill=(38, 98, 210), outline=(20, 50, 120))

    # Center reference object: Yellow square at [168, 252] x [168, 252]
    draw.rectangle([174, 174, 246, 246], fill=(242, 198, 35), outline=(150, 110, 10), width=4)

    # Bottom-left object: Purple diamond at [56, 140] x [308, 392]
    draw.polygon([(98, 314), (134, 350), (98, 386), (62, 350)], fill=(138, 58, 185), outline=(70, 25, 100))

    # Bottom-right object: Teal horizontal bar at [308, 420] x [336, 392]
    draw.rectangle([316, 344, 412, 384], fill=(32, 165, 152), outline=(15, 90, 82), width=4)

    return img


def _cell_box(r0: int, c0: int, r1: int, c1: int) -> tuple[int, int, int, int]:
    """Return inclusive PIL rectangle [x0, y0, x1-1, y1-1] covering grid rows [r0, r1), cols [c0, c1)."""
    return (c0 * CELL, r0 * CELL, c1 * CELL - 1, r1 * CELL - 1)


def _apply_region_edit(
    base: Image.Image,
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    drawer_fn,
) -> Image.Image:
    """Copy `base` and apply edits strictly inside pixel box [c0*28, c1*28) x [r0*28, r1*28)."""
    edited = base.copy()
    x0, y0, x1_inc, y1_inc = _cell_box(r0, c0, r1, c1)
    # Render into an exact-sized crop so no stroke/anti-aliasing can leak outside the cell boundary!
    crop_w = (c1 - c0) * CELL
    crop_h = (r1 - r0) * CELL
    patch = edited.crop((x0, y0, x0 + crop_w, y0 + crop_h))
    draw = ImageDraw.Draw(patch)
    drawer_fn(draw, crop_w, crop_h)
    edited.paste(patch, (x0, y0))
    return edited


def build_synthetic_smoke_pairs(save_dir: Optional[str | Path] = None) -> list[FramePairSample]:
    """Build the 5 deterministic synthetic smoke-test pairs (0%, ~5%, ~5% bg, ~20%, ~40%)."""
    base = _draw_base_scene()

    # Pair 0: Identical-frame control (0% changed, C = empty)
    pair0_f1 = base.copy()
    pair0_f2 = base.copy()

    # Pair 1: ~5% changed (3x4 = 12/256 = 4.69%) on the queried top-left object
    # Replace red circle in rows [1,4), cols [1,5) with a bright green square
    def _edit_p1(draw: ImageDraw.ImageDraw, w: int, h: int) -> None:
        draw.rectangle([0, 0, w - 1, h - 1], fill=(232, 238, 246))
        draw.rectangle([12, 10, w - 12, h - 10], fill=(35, 178, 76), outline=(14, 96, 36), width=4)

    pair1_f1 = base.copy()
    pair1_f2 = _apply_region_edit(base, 1, 1, 4, 5, _edit_p1)

    # Pair 2: ~5% changed (3x4 = 12/256 = 4.69%) in the distant bottom-right corner (off-target)
    # Question still asks about the unchanged red circle in the top-left!
    def _edit_p2(draw: ImageDraw.ImageDraw, w: int, h: int) -> None:
        draw.rectangle([0, 0, w - 1, h - 1], fill=(252, 222, 178))
        draw.ellipse([14, 10, w - 14, h - 10], fill=(235, 112, 22), outline=(140, 55, 8), width=4)

    pair2_f1 = base.copy()
    pair2_f2 = _apply_region_edit(base, 12, 11, 15, 15, _edit_p2)

    # Pair 3: ~20% changed (7x7 = 49/256 = 19.14%) in center-left rows [4,11), cols [1,8)
    # Places a bold blue triangle to the LEFT of the yellow square
    def _edit_p3(draw: ImageDraw.ImageDraw, w: int, h: int) -> None:
        draw.rectangle([0, 0, w - 1, h - 1], fill=(216, 232, 242))
        draw.polygon([(w // 2, 18), (22, h - 22), (w - 22, h - 22)], fill=(30, 92, 215), outline=(15, 42, 120))
        draw.ellipse([w // 2 - 20, h // 2 + 10, w // 2 + 20, h // 2 + 50], fill=(255, 255, 255))

    pair3_f1 = base.copy()
    pair3_f2 = _apply_region_edit(base, 4, 1, 11, 8, _edit_p3)

    # Pair 4: ~40% changed (13x8 = 104/256 = 40.625%) covering most of the right half rows [1,14), cols [8,16)
    # Adds multiple vibrant shapes on a warm coral background on the right side
    def _edit_p4(draw: ImageDraw.ImageDraw, w: int, h: int) -> None:
        draw.rectangle([0, 0, w - 1, h - 1], fill=(250, 226, 214))
        draw.ellipse([20, 20, 100, 100], fill=(220, 48, 86), outline=(110, 18, 40), width=4)
        draw.rectangle([120, 28, 202, 106], fill=(38, 168, 92), outline=(18, 86, 46), width=4)
        draw.polygon([(62, 138), (18, 222), (106, 222)], fill=(42, 102, 218), outline=(18, 46, 110))
        draw.ellipse([122, 142, 202, 222], fill=(240, 168, 28), outline=(140, 90, 12), width=4)
        draw.rectangle([26, 258, 198, 336], fill=(134, 56, 186), outline=(66, 24, 98), width=4)

    pair4_f1 = base.copy()
    pair4_f2 = _apply_region_edit(base, 1, 8, 14, 16, _edit_p4)

    samples = [
        FramePairSample(
            pair_id="syn_00_identical_control",
            frame1=pair0_f1,
            frame2=pair0_f2,
            question="What color is the circle in the top-left corner? Answer in one short phrase.",
            question_type="readout",
            dataset="synthetic_smoke",
            expected_change_pct=0.0,
            is_identical_control=True,
            metadata={"edit_region_cells": None, "edit_relation_to_query": "none"},
        ),
        FramePairSample(
            pair_id="syn_01_change_05pct_readout",
            frame1=pair1_f1,
            frame2=pair1_f2,
            question="What shape and color is the object in the top-left corner? Answer in one short phrase.",
            question_type="readout",
            dataset="synthetic_smoke",
            expected_change_pct=5.0,
            is_identical_control=False,
            metadata={"edit_region_cells": [1, 1, 4, 5], "edit_relation_to_query": "on_target"},
        ),
        FramePairSample(
            pair_id="syn_02_change_05pct_bg_readout",
            frame1=pair2_f1,
            frame2=pair2_f2,
            question="What color is the circle in the top-left corner? Answer in one short phrase.",
            question_type="readout",
            dataset="synthetic_smoke",
            expected_change_pct=5.0,
            is_identical_control=False,
            metadata={"edit_region_cells": [12, 11, 15, 15], "edit_relation_to_query": "off_target_background"},
        ),
        FramePairSample(
            pair_id="syn_03_change_20pct_spatial",
            frame1=pair3_f1,
            frame2=pair3_f2,
            question="Is there a large blue triangle to the left of the yellow square? Answer yes or no.",
            question_type="spatial",
            dataset="synthetic_smoke",
            expected_change_pct=20.0,
            is_identical_control=False,
            metadata={"edit_region_cells": [4, 1, 11, 8], "edit_relation_to_query": "spatial_subject"},
        ),
        FramePairSample(
            pair_id="syn_04_change_40pct_spatial",
            frame1=pair4_f1,
            frame2=pair4_f2,
            question="Which side of the image contains more colored shapes, the left half or the right half? Answer concisely.",
            question_type="spatial",
            dataset="synthetic_smoke",
            expected_change_pct=40.0,
            is_identical_control=False,
            metadata={"edit_region_cells": [1, 8, 14, 16], "edit_relation_to_query": "large_region"},
        ),
    ]

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for s in samples:
            s.frame1.save(out_dir / f"{s.pair_id}_frame1.png")
            s.frame2.save(out_dir / f"{s.pair_id}_frame2.png")

    return samples
