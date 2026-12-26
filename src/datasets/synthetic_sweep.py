"""Loader #1: Controlled synthetic changed-area + edit-position sweep for RQ1.

Sweeps:
  - Changed areas : 0% (identical controls), 5%, 10%, 20%, 40%, 60%
  - Edit positions: top_left (early causal tokens), center, bottom_right (late causal tokens)
  - Question types: readout (color/attribute + OCR code readout) and spatial relations

All frames are rendered at 448x448 (16x16 grid of 28x28 Qwen2.5-VL merged patches),
with every edit region snapped strictly to 28px cell boundaries so |C|/N matches the
target changed area cleanly with zero anti-aliasing bleed outside C.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from PIL import Image, ImageDraw, ImageFont

from ..runner import FramePairSample


CELL = 28
GRID_SIDE = 16
CANVAS = GRID_SIDE * CELL  # 448x448 -> 256 visual tokens on Qwen2.5-VL

SWEEP_AREAS_PCT: tuple[int, ...] = (5, 10, 20, 40, 60)
SWEEP_POSITIONS: tuple[str, ...] = ("top_left", "center", "bottom_right")

# Exact cell box dimensions (rows, cols) on the 16x16 grid (N=256):
#   5%  -> 3x4  =  12 / 256 ( 4.69%)
#   10% -> 5x5  =  25 / 256 ( 9.77%)
#   20% -> 7x7  =  49 / 256 (19.14%)
#   40% -> 10x10= 100 / 256 (39.06%)
#   60% -> 12x13= 156 / 256 (60.94%)
AREA_TO_CELL_DIMS: dict[int, tuple[int, int]] = {
    5: (3, 4),
    10: (5, 5),
    20: (7, 7),
    40: (10, 10),
    60: (12, 13),
}


def _load_font(size: int) -> ImageFont.ImageFont:
    """Load a crisp scalable font (Pillow >=10 supports load_default(size=...)), with safe fallback."""
    for candidate in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except Exception:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _draw_centered_label(draw: ImageDraw.ImageDraw, cx: int, cy: int, text: str, size: int = 24, fill=(255, 255, 255)) -> None:
    font = _load_font(size)
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((cx - tw / 2, cy - th / 2 - bbox[1]), text, fill=fill, font=font)
    except Exception:
        draw.text((cx - 12, cy - 8), text, fill=fill, font=font)


def _draw_base_sweep_scene() -> Image.Image:
    """Structured 448x448 tabletop scene with 5 distinct colored shapes + large OCR tags.

    Layout (all anchors clearly separated across quadrants):
      - Top-left     (cells r=1..4,  c=1..4)  : Red Circle      labeled "A1"
      - Top-right    (cells r=1..4,  c=11..15): Blue Triangle   labeled "B2"
      - Center       (cells r=6..9,  c=6..9)  : Yellow Square   labeled "C3"
      - Bottom-left  (cells r=11..14,c=1..4)  : Purple Diamond  labeled "D4"
      - Bottom-right (cells r=11..14,c=11..15): Teal Rectangle  labeled "E5"
    """
    img = Image.new("RGB", (CANVAS, CANVAS), color=(238, 241, 245))
    draw = ImageDraw.Draw(img)

    # Distinct upper/lower background bands + subtle quadrant dividers
    draw.rectangle([0, 0, CANVAS - 1, CANVAS // 2 - 1], fill=(232, 239, 248))
    draw.rectangle([0, CANVAS // 2, CANVAS - 1, CANVAS - 1], fill=(226, 220, 210))
    draw.line([0, CANVAS // 2, CANVAS - 1, CANVAS // 2], fill=(145, 150, 160), width=3)
    draw.line([CANVAS // 2, 0, CANVAS // 2, CANVAS - 1], fill=(182, 186, 194), width=2)

    # Top-left: Red Circle "A1" inside [28..112] x [28..112]
    draw.ellipse([32, 32, 108, 108], fill=(214, 42, 42), outline=(115, 18, 18), width=4)
    _draw_centered_label(draw, 70, 70, "A1", size=24, fill=(255, 255, 255))

    # Top-right: Blue Triangle "B2" inside [308..420] x [28..140]
    draw.polygon([(364, 34), (314, 134), (414, 134)], fill=(36, 94, 212), outline=(16, 44, 118))
    _draw_centered_label(draw, 364, 102, "B2", size=22, fill=(255, 255, 255))

    # Center: Yellow Square "C3" inside [168..252] x [168..252]
    draw.rectangle([172, 172, 248, 248], fill=(242, 198, 34), outline=(148, 108, 10), width=4)
    _draw_centered_label(draw, 210, 210, "C3", size=24, fill=(25, 25, 25))

    # Bottom-left: Purple Diamond "D4" inside [28..112] x [308..392]
    draw.polygon([(70, 310), (110, 350), (70, 390), (30, 350)], fill=(138, 56, 188), outline=(66, 22, 98))
    _draw_centered_label(draw, 70, 350, "D4", size=20, fill=(255, 255, 255))

    # Bottom-right: Teal Rectangle "E5" inside [308..420] x [316..384]
    draw.rectangle([312, 320, 416, 380], fill=(28, 162, 148), outline=(12, 86, 78), width=4)
    _draw_centered_label(draw, 364, 350, "E5", size=24, fill=(255, 255, 255))

    return img


def compute_edit_cell_box(area_pct: int, position: str) -> tuple[int, int, int, int]:
    """Return exact `(r0, c0, r1, c1)` cell bounds on the 16x16 grid for `(area_pct, position)`."""
    if area_pct not in AREA_TO_CELL_DIMS:
        raise ValueError(f"Unsupported area_pct={area_pct}; choose from {sorted(AREA_TO_CELL_DIMS)}")
    h_cells, w_cells = AREA_TO_CELL_DIMS[area_pct]

    if position == "top_left":
        r0, c0 = 0, 0
    elif position == "center":
        r0 = (GRID_SIDE - h_cells) // 2
        c0 = (GRID_SIDE - w_cells) // 2
    elif position == "bottom_right":
        r0 = GRID_SIDE - h_cells
        c0 = GRID_SIDE - w_cells
    else:
        raise ValueError(f"Unsupported position={position}; choose from {SWEEP_POSITIONS}")

    return r0, c0, r0 + h_cells, c0 + w_cells


def _render_edit_patch(
    base: Image.Image,
    cell_box: tuple[int, int, int, int],
    position: str,
    area_pct: int,
) -> Image.Image:
    """Apply a crisp high-contrast visual edit strictly inside `cell_box` (zero bleed outside)."""
    r0, c0, r1, c1 = cell_box
    x0, y0 = c0 * CELL, r0 * CELL
    crop_w, crop_h = (c1 - c0) * CELL, (r1 - r0) * CELL

    edited = base.copy()
    patch = Image.new("RGB", (crop_w, crop_h))
    draw = ImageDraw.Draw(patch)

    # Position-dependent palette & object so every edit has unmistakable visual + OCR + spatial change
    if position == "top_left":
        bg = (218, 244, 224)
        fill = (32, 168, 72)
        outline = (14, 88, 36)
        code = "G7"
        draw.rectangle([0, 0, crop_w - 1, crop_h - 1], fill=bg)
        pad_x, pad_y = max(8, crop_w // 8), max(8, crop_h // 8)
        draw.rectangle([pad_x, pad_y, crop_w - pad_x, crop_h - pad_y], fill=fill, outline=outline, width=4)
        _draw_centered_label(draw, crop_w // 2, crop_h // 2, code, size=max(20, min(42, crop_h // 3)))
    elif position == "center":
        bg = (252, 232, 214)
        fill = (232, 108, 24)
        outline = (138, 52, 8)
        code = "K8"
        draw.rectangle([0, 0, crop_w - 1, crop_h - 1], fill=bg)
        pad_x, pad_y = max(8, crop_w // 8), max(8, crop_h // 8)
        draw.ellipse([pad_x, pad_y, crop_w - pad_x, crop_h - pad_y], fill=fill, outline=outline, width=4)
        _draw_centered_label(draw, crop_w // 2, crop_h // 2, code, size=max(20, min(42, crop_h // 3)))
    else:  # bottom_right
        bg = (246, 224, 236)
        fill = (196, 36, 118)
        outline = (102, 14, 58)
        code = "M9"
        draw.rectangle([0, 0, crop_w - 1, crop_h - 1], fill=bg)
        pad_x, pad_y = max(8, crop_w // 8), max(8, crop_h // 8)
        draw.polygon(
            [(crop_w // 2, pad_y), (pad_x, crop_h - pad_y), (crop_w - pad_x, crop_h - pad_y)],
            fill=fill,
            outline=outline,
        )
        _draw_centered_label(draw, crop_w // 2, int(crop_h * 0.62), code, size=max(18, min(38, crop_h // 3)))

    # For large edits (40%, 60%), add a small secondary accent circle inside the edited box
    if area_pct >= 40:
        r_acc = max(12, min(crop_w, crop_h) // 10)
        draw.ellipse(
            [12, 12, 12 + 2 * r_acc, 12 + 2 * r_acc],
            fill=(255, 255, 255),
            outline=(40, 40, 40),
            width=3,
        )

    edited.paste(patch, (x0, y0))
    return edited


def _causal_downstream_u_fraction(cell_box: tuple[int, int, int, int]) -> float:
    """Fraction of unchanged tokens U that appear AFTER the first changed token min(C) in raster order."""
    r0, c0, r1, c1 = cell_box
    c_indices = {r * GRID_SIDE + c for r in range(r0, r1) for c in range(c0, c1)}
    u_indices = [idx for idx in range(GRID_SIDE * GRID_SIDE) if idx not in c_indices]
    if not u_indices or not c_indices:
        return 0.0
    first_c = min(c_indices)
    return float(sum(1 for u in u_indices if u > first_c) / len(u_indices))


def _questions_for_condition(position: str) -> list[tuple[str, str, str, str]]:
    """Return 3 targeted questions per (area, position): (subtype, question_type, target_rel, question_text).

    - readout_attr: asks about an unchanged or edited corner object's color/shape
    - readout_ocr : asks to read the crisp 2-character OCR code
    - spatial     : asks a spatial relational question between objects
    """
    if position == "top_left":
        # Edit is at top-left (early tokens): test both on-target and causal-downstream unchanged bottom-right!
        return [
            (
                "readout_attr",
                "readout",
                "on_target",
                "What color and shape is the main object in the top-left corner? Answer concisely.",
            ),
            (
                "readout_ocr",
                "readout",
                "downstream_unchanged",
                "What two-character code is written inside the teal rectangle in the bottom-right corner? Answer with only the code.",
            ),
            (
                "spatial",
                "spatial",
                "cross_region",
                "Is the green shape located above or below the purple diamond? Answer concisely.",
            ),
        ]
    if position == "center":
        return [
            (
                "readout_attr",
                "readout",
                "on_target",
                "What color and shape is the object in the center of the image? Answer concisely.",
            ),
            (
                "readout_ocr",
                "readout",
                "on_target",
                "What two-character code is written in the center of the image? Answer with only the code.",
            ),
            (
                "spatial",
                "spatial",
                "cross_region",
                "Is the orange circle positioned between the red circle and the teal rectangle? Answer yes or no.",
            ),
        ]
    # bottom_right: edit is at late causal tokens (almost no downstream U tokens!)
    return [
        (
            "readout_attr",
            "readout",
            "on_target",
            "What color and shape is the main object in the bottom-right corner? Answer concisely.",
        ),
        (
            "readout_ocr",
            "readout",
            "upstream_unchanged",
            "What two-character code is written inside the red circle in the top-left corner? Answer with only the code.",
        ),
        (
            "spatial",
            "spatial",
            "cross_region",
            "Is the pink triangle to the left or to the right of the purple diamond? Answer concisely.",
        ),
    ]


def build_synthetic_area_position_sweep(
    areas_pct: Sequence[int] = SWEEP_AREAS_PCT,
    positions: Sequence[str] = SWEEP_POSITIONS,
    include_controls: bool = True,
    save_dir: Optional[str | Path] = None,
) -> list[FramePairSample]:
    """Build the controlled synthetic area x position x question-type sweep for RQ1.

    Default configuration yields 48 pairs:
      - 3 identical-frame controls (0%, covering readout_attr, readout_ocr, spatial)
      - 5 areas (5, 10, 20, 40, 60%) x 3 positions (top_left, center, bottom_right) x 3 question subtypes = 45 pairs
    """
    base = _draw_base_sweep_scene()
    samples: list[FramePairSample] = []

    if include_controls:
        control_specs = [
            (
                "sweep_00_ctrl_readout_attr",
                "readout",
                "readout_attr",
                "What color and shape is the main object in the top-left corner? Answer concisely.",
            ),
            (
                "sweep_00_ctrl_readout_ocr",
                "readout",
                "readout_ocr",
                "What two-character code is written inside the red circle in the top-left corner? Answer with only the code.",
            ),
            (
                "sweep_00_ctrl_spatial",
                "spatial",
                "spatial",
                "Is the blue triangle to the left or to the right of the red circle? Answer concisely.",
            ),
        ]
        for pid, qtype, subtype, qtext in control_specs:
            samples.append(
                FramePairSample(
                    pair_id=pid,
                    frame1=base.copy(),
                    frame2=base.copy(),
                    question=qtext,
                    question_type=qtype,
                    dataset="synthetic_sweep",
                    expected_change_pct=0.0,
                    is_identical_control=True,
                    metadata={
                        "edit_position": "none",
                        "edit_region_cells": None,
                        "question_subtype": subtype,
                        "edit_relation_to_query": "none",
                        "downstream_u_fraction": 0.0,
                    },
                )
            )

    for area_pct in areas_pct:
        for position in positions:
            cell_box = compute_edit_cell_box(area_pct, position)
            frame2 = _render_edit_patch(base, cell_box, position=position, area_pct=area_pct)
            downstream_frac = round(_causal_downstream_u_fraction(cell_box), 4)

            for subtype, qtype, target_rel, qtext in _questions_for_condition(position):
                pair_id = f"sweep_a{area_pct:02d}_{position}_{subtype}"
                samples.append(
                    FramePairSample(
                        pair_id=pair_id,
                        frame1=base.copy(),
                        frame2=frame2,
                        question=qtext,
                        question_type=qtype,
                        dataset="synthetic_sweep",
                        expected_change_pct=float(area_pct),
                        is_identical_control=False,
                        metadata={
                            "edit_position": position,
                            "edit_region_cells": list(cell_box),
                            "question_subtype": subtype,
                            "edit_relation_to_query": target_rel,
                            "downstream_u_fraction": downstream_frac,
                        },
                    )
                )

    if save_dir is not None:
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        # Save unique base frame once + each unique (area, position) edited frame once to avoid duplicate PNGs
        base.save(out / "base_frame1.png")
        saved_f2: set[tuple[int, str]] = set()
        for s in samples:
            pos = s.metadata.get("edit_position", "none")
            area = int(round(s.expected_change_pct or 0))
            if not s.is_identical_control and (area, pos) not in saved_f2:
                s.frame2.save(out / f"frame2_a{area:02d}_{pos}.png")
                saved_f2.add((area, pos))

    return samples
