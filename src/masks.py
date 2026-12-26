"""Exact pixel-to-visual-token grid mapping, C/U partitioning, and debug overlay rendering.

Pixel difference scale convention (documented across the codebase):
- All pixel L1 differences (`patch_mean_l1`, `patch_max_l1`) are computed on RGB images
  in the **[0, 255] float32** scale (averaged across the 3 RGB channels per pixel).
- When `pixel_threshold == 0.0` (synthetic lossless mode):
    token i is in C (Direct) iff `patch_max_l1[i] > 0.0` (any pixel difference > 0).
- When `pixel_threshold > 0.0` (real / compressed video mode):
    token i is in C (Direct) iff `patch_mean_l1[i] > pixel_threshold`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
from PIL import Image


@dataclass
class TokenGridSpec:
    """Exact spatial layout of LLM visual tokens on the resized encoder input image."""

    model_family: str
    resized_height: int
    resized_width: int
    llm_grid_h: int
    llm_grid_w: int
    cell_h: int  # Height of one LLM visual token's receptive patch in resized pixels
    cell_w: int  # Width of one LLM visual token's receptive patch in resized pixels
    patch_size: int
    merge_or_scale: int

    @property
    def num_tokens(self) -> int:
        return self.llm_grid_h * self.llm_grid_w

    def token_bbox(self, token_idx: int) -> tuple[int, int, int, int]:
        """Return (y0, x0, y1, x1) pixel bounds in the resized image for row-major token_idx."""
        r = token_idx // self.llm_grid_w
        c = token_idx % self.llm_grid_w
        y0 = r * self.cell_h
        x0 = c * self.cell_w
        return y0, x0, y0 + self.cell_h, x0 + self.cell_w


@dataclass
class PatchChangeMask:
    """Result of partitioning visual tokens into Direct (C) vs. Indirect (U)."""

    grid: TokenGridSpec
    mask_c: np.ndarray  # shape [N_vis], dtype bool (True = C Direct, False = U Indirect)
    patch_mean_l1: np.ndarray  # shape [N_vis], dtype float32, [0, 255] scale
    patch_max_l1: np.ndarray  # shape [N_vis], dtype float32, [0, 255] scale
    pixel_threshold: float
    threshold_rule: str
    changed_pixel_fraction: float  # fraction of covered pixels with any RGB diff > 0
    resized_frame1: np.ndarray  # [H, W, 3] uint8 in exact encoder coordinate space
    resized_frame2: np.ndarray  # [H, W, 3] uint8 in exact encoder coordinate space

    @property
    def num_tokens(self) -> int:
        return int(self.mask_c.size)

    @property
    def num_direct(self) -> int:
        return int(self.mask_c.sum())

    @property
    def num_indirect(self) -> int:
        return int((~self.mask_c).sum())

    @property
    def changed_token_fraction(self) -> float:
        return float(self.mask_c.mean()) if self.mask_c.size > 0 else 0.0


def build_qwen25_grid_spec(
    image_grid_thw: tuple[int, int, int] | list[int],
    patch_size: int = 14,
    merge_size: int = 2,
) -> TokenGridSpec:
    """Construct exact LLM visual token grid spec from Qwen2.5-VL `image_grid_thw`.

    In Qwen2VLImageProcessor & Qwen2_5_VisionTransformerPretrainedModel:
    - Raw patches form a `(grid_h, grid_w)` grid of `patch_size x patch_size` pixels.
    - Merger pools `merge_size x merge_size` adjacent patches into 1 LLM visual token.
    - Window reordering is undone via `reverse_indices = torch.argsort(window_index)`,
      so final LLM visual tokens are strictly row-major over `(grid_h // merge_size, grid_w // merge_size)`.
    """
    grid_t, grid_h, grid_w = (int(image_grid_thw[0]), int(image_grid_thw[1]), int(image_grid_thw[2]))
    if grid_t != 1:
        raise ValueError(f"Single-frame RQ1 expects grid_t == 1, got {grid_t}")
    if grid_h % merge_size != 0 or grid_w % merge_size != 0:
        raise ValueError(f"grid_h={grid_h}, grid_w={grid_w} must be divisible by merge_size={merge_size}")
    return TokenGridSpec(
        model_family="qwen25_vl",
        resized_height=grid_h * patch_size,
        resized_width=grid_w * patch_size,
        llm_grid_h=grid_h // merge_size,
        llm_grid_w=grid_w // merge_size,
        cell_h=patch_size * merge_size,
        cell_w=patch_size * merge_size,
        patch_size=patch_size,
        merge_or_scale=merge_size,
    )


def build_smolvlm2_grid_spec(
    image_size: int = 384,
    patch_size: int = 14,
    scale_factor: int = 3,
) -> TokenGridSpec:
    """Construct exact LLM visual token grid spec for SmolVLM2 (`do_image_splitting=False`).

    In SmolVLMImageProcessor (`do_image_splitting=False`) & SmolVLMConnector.pixel_shuffle:
    - Image is resized to square `(image_size, image_size)` (e.g. 384x384).
    - SigLIP Conv2d(kernel_size=patch_size, stride=patch_size) extracts `grid_side = image_size // patch_size`
      patches per side (27x27 for 384/14, covering pixels [0, 378)).
    - `pixel_shuffle` collapses each `scale_factor x scale_factor` block into 1 LLM visual token
      in strict row-major order over `(grid_side // scale_factor, grid_side // scale_factor)` (9x9 = 81).
    """
    grid_side = image_size // patch_size
    if grid_side % scale_factor != 0:
        raise ValueError(f"grid_side={grid_side} must be divisible by scale_factor={scale_factor}")
    llm_side = grid_side // scale_factor
    cell = patch_size * scale_factor
    return TokenGridSpec(
        model_family="smolvlm2",
        resized_height=image_size,
        resized_width=image_size,
        llm_grid_h=llm_side,
        llm_grid_w=llm_side,
        cell_h=cell,
        cell_w=cell,
        patch_size=patch_size,
        merge_or_scale=scale_factor,
    )


def resize_to_grid(
    image: Image.Image,
    grid: TokenGridSpec,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> np.ndarray:
    """Resize PIL RGB image to exact encoder input dimensions `(grid.resized_width, grid.resized_height)`."""
    rgb = image.convert("RGB")
    if rgb.size != (grid.resized_width, grid.resized_height):
        rgb = rgb.resize((grid.resized_width, grid.resized_height), resample=resample)
    return np.asarray(rgb, dtype=np.uint8)


def compute_patch_change_mask(
    frame1: Image.Image,
    frame2: Image.Image,
    grid: TokenGridSpec,
    pixel_threshold: float = 0.0,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> PatchChangeMask:
    """Partition visual tokens into Direct (C) vs. Indirect (U) on the exact encoder grid.

    All differences are computed in [0, 255] RGB float32 scale:
    - Per-pixel L1 diff across RGB channels: `mean(|I2 - I1|, axis=-1)` (and max across channels for exact test).
    - `patch_mean_l1[i]`: mean of `|I2 - I1|` over all pixels & RGB channels in token i's patch.
    - `patch_max_l1[i]`: max of `|I2 - I1|` over all pixels & RGB channels in token i's patch.
    - If `pixel_threshold == 0.0`: `C = {i : patch_max_l1[i] > 0.0}` (exact synthetic lossless rule).
    - If `pixel_threshold > 0.0`: `C = {i : patch_mean_l1[i] > pixel_threshold}` (real/compressed video rule).
    """
    arr1 = resize_to_grid(frame1, grid, resample=resample)
    arr2 = resize_to_grid(frame2, grid, resample=resample)

    diff = np.abs(arr2.astype(np.float32) - arr1.astype(np.float32))  # [H, W, 3] in [0, 255]

    covered_h = grid.llm_grid_h * grid.cell_h
    covered_w = grid.llm_grid_w * grid.cell_w
    diff_covered = diff[:covered_h, :covered_w, :]

    # Reshape into [llm_h, cell_h, llm_w, cell_w, 3] -> [llm_h, llm_w, cell_h, cell_w, 3]
    blocks = diff_covered.reshape(
        grid.llm_grid_h, grid.cell_h, grid.llm_grid_w, grid.cell_w, 3
    ).transpose(0, 2, 1, 3, 4)

    patch_mean_l1 = blocks.mean(axis=(2, 3, 4)).reshape(-1).astype(np.float32)
    patch_max_l1 = blocks.max(axis=(2, 3, 4)).reshape(-1).astype(np.float32)

    if pixel_threshold <= 0.0:
        mask_c = patch_max_l1 > 0.0
        rule = "patch_max_l1 > 0.0 (exact lossless RGB [0,255])"
    else:
        mask_c = patch_mean_l1 > float(pixel_threshold)
        rule = f"patch_mean_l1 > {pixel_threshold:.4f} (mean L1 RGB [0,255])"

    changed_pixel_fraction = float((diff_covered.max(axis=-1) > 0.0).mean())

    return PatchChangeMask(
        grid=grid,
        mask_c=mask_c,
        patch_mean_l1=patch_mean_l1,
        patch_max_l1=patch_max_l1,
        pixel_threshold=float(pixel_threshold),
        threshold_rule=rule,
        changed_pixel_fraction=changed_pixel_fraction,
        resized_frame1=arr1,
        resized_frame2=arr2,
    )


def save_debug_mask_overlay(
    patch_mask: PatchChangeMask,
    output_path: str | Path,
    pair_id: str,
    annotate_indices: bool = True,
    title_extra: Optional[str] = None,
) -> Path:
    """Save a 3-panel visual alignment check: Frame 1 | Frame 2 | Frame 2 + C (red) / U (blue) grid."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    grid = patch_mask.grid

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), dpi=140)
    axes[0].imshow(patch_mask.resized_frame1)
    axes[0].set_title(f"Frame 1 ({grid.resized_width}x{grid.resized_height})")
    axes[0].axis("off")

    axes[1].imshow(patch_mask.resized_frame2)
    axes[1].set_title(
        f"Frame 2 (changed pixels: {100.0 * patch_mask.changed_pixel_fraction:.1f}%)"
    )
    axes[1].axis("off")

    ax = axes[2]
    ax.imshow(patch_mask.resized_frame2)

    # Draw every LLM visual token cell
    for idx in range(grid.num_tokens):
        y0, x0, y1, x1 = grid.token_bbox(idx)
        is_c = bool(patch_mask.mask_c[idx])
        face = (0.90, 0.15, 0.15, 0.38) if is_c else (0.12, 0.45, 0.90, 0.18)
        edge = (0.95, 0.10, 0.10, 0.85) if is_c else (0.20, 0.55, 0.95, 0.55)
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor=face,
                edgecolor=edge,
                linewidth=0.8 if is_c else 0.5,
            )
        )
        if annotate_indices:
            # Show indices sparsely on larger grids so labels stay readable
            step = 1 if grid.num_tokens <= 100 else 2
            r = idx // grid.llm_grid_w
            c = idx % grid.llm_grid_w
            if (r % step == 0 and c % step == 0) or is_c:
                if grid.num_tokens <= 100 or (is_c and (r + c) % 2 == 0) or (r % 4 == 0 and c % 4 == 0):
                    ax.text(
                        x0 + (x1 - x0) * 0.5,
                        y0 + (y1 - y0) * 0.5,
                        str(idx),
                        color="white",
                        fontsize=5.5 if grid.num_tokens > 100 else 7.0,
                        ha="center",
                        va="center",
                        weight="bold" if is_c else "normal",
                        bbox=dict(boxstyle="square,pad=0.08", facecolor="black", alpha=0.35, edgecolor="none"),
                    )

    # Mark any uncovered remainder border (e.g., 6px right/bottom border in SmolVLM2 384 vs 27*14=378)
    covered_h = grid.llm_grid_h * grid.cell_h
    covered_w = grid.llm_grid_w * grid.cell_w
    if covered_h < grid.resized_height:
        ax.add_patch(
            Rectangle(
                (0, covered_h),
                grid.resized_width,
                grid.resized_height - covered_h,
                facecolor=(0.5, 0.5, 0.5, 0.5),
                edgecolor="yellow",
                hatch="//",
                linewidth=0.6,
            )
        )
    if covered_w < grid.resized_width:
        ax.add_patch(
            Rectangle(
                (covered_w, 0),
                grid.resized_width - covered_w,
                covered_h,
                facecolor=(0.5, 0.5, 0.5, 0.5),
                edgecolor="yellow",
                hatch="//",
                linewidth=0.6,
            )
        )

    ax.set_title(
        f"Visual Token Grid ({grid.llm_grid_h}x{grid.llm_grid_w}={grid.num_tokens})\n"
        f"|C|={patch_mask.num_direct} ({100.0 * patch_mask.changed_token_fraction:.1f}%), "
        f"|U|={patch_mask.num_indirect}"
    )
    ax.axis("off")

    legend_handles = [
        Patch(facecolor=(0.90, 0.15, 0.15, 0.55), edgecolor=(0.95, 0.10, 0.10, 1.0), label="C: Direct (changed)"),
        Patch(facecolor=(0.12, 0.45, 0.90, 0.35), edgecolor=(0.20, 0.55, 0.95, 0.9), label="U: Indirect (unchanged)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8, framealpha=0.85)

    suptitle = f"{pair_id} | {grid.model_family} | rule: {patch_mask.threshold_rule}"
    if title_extra:
        suptitle = f"{suptitle} | {title_extra}"
    fig.suptitle(suptitle, fontsize=10, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
