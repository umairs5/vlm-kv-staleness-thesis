"""Configuration dataclasses and model presets for RQ1 experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal, Optional


ModelFamily = Literal["qwen25_vl", "smolvlm2"]


@dataclass
class ModelSpec:
    """Configuration for a target frozen VLM."""

    family: ModelFamily
    model_id: str
    dtype: str = "bfloat16"
    attn_implementation: str = "eager"
    # Qwen2.5-VL fixed resolution settings (keeps Frame 1 and Frame 2 1-to-1 aligned).
    # 448x448 => 16x16 = 256 visual tokens (each 28x28 pixels after 2x2 merge of 14x14 patches).
    fixed_width: int = 448
    fixed_height: int = 448
    # SmolVLM2 settings: disable dynamic splitting so Frame 1 and Frame 2 share a fixed square grid.
    smolvlm_do_image_splitting: bool = False
    smolvlm_image_size: int = 384

    @property
    def fixed_pixels(self) -> int:
        return self.fixed_width * self.fixed_height


MODEL_PRESETS: dict[str, ModelSpec] = {
    "qwen25_vl_3b": ModelSpec(
        family="qwen25_vl",
        model_id="Qwen/Qwen2.5-VL-3B-Instruct",
        dtype="bfloat16",
        attn_implementation="eager",
        fixed_width=448,
        fixed_height=448,
    ),
    "smolvlm2_2.2b": ModelSpec(
        family="smolvlm2",
        model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        dtype="bfloat16",
        attn_implementation="eager",
        fixed_width=384,
        fixed_height=384,
        smolvlm_do_image_splitting=False,
        smolvlm_image_size=384,
    ),
}


@dataclass
class RQ1Config:
    """Top-level configuration for an RQ1 measurement run."""

    model: ModelSpec = field(default_factory=lambda: MODEL_PRESETS["qwen25_vl_3b"])
    output_dir: Path = Path("results")
    debug_masks_dir: Path = Path("debug_masks")
    run_name: str = "rq1_smoke_qwen25_vl_3b"
    # Pixel-change threshold on [0, 255] RGB scale:
    # - pixel_threshold == 0.0 (synthetic lossless mode): a patch is in C iff patch_max_l1 > 0.0
    # - pixel_threshold > 0.0 (real/compressed video mode): a patch is in C iff patch_mean_l1 > pixel_threshold
    pixel_threshold: float = 0.0
    max_new_tokens: int = 32
    save_debug_overlays: bool = True
    write_parquet: bool = True
    # Also store per-token continuous vectors (patch_mean_l1, patch_max_l1, layer0_l2) in JSONL
    # so thresholds and RQ2 embedding signals can be swept offline without re-running GPU passes.
    log_per_token_signals: bool = True
    # Verification assertions
    strict_assertions: bool = True
    identical_drift_atol: float = 1e-4
    device: Optional[str] = None  # None -> auto ("cuda" if available else "cpu")

    def to_dict(self) -> dict:
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        data["debug_masks_dir"] = str(self.debug_masks_dir)
        return data
