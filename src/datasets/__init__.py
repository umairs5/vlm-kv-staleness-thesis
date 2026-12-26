"""Dataset loaders for RQ1: synthetic area+position sweep, CDnet 2014, and OVO-Bench."""

from .cdnet2014 import (
    CDNET_HARD_SHADOW,
    CDNET_MOTION,
    CDNET_OUTSIDE_ROI,
    CDNET_STATIC,
    CDNET_UNKNOWN_MOTION,
    build_cdnet_frame_pairs,
    calibrate_cdnet_pixel_threshold,
    download_cdnet_sequence,
)
from .ovo_bench import (
    OVO_READOUT_TASKS,
    OVO_SPATIAL_TASKS,
    download_ovo_annotations,
    load_ovo_bench_pairs,
    stream_ovo_bench_subset,
)
from .synthetic_sweep import (
    SWEEP_AREAS_PCT,
    SWEEP_POSITIONS,
    build_synthetic_area_position_sweep,
)

__all__ = [
    "SWEEP_AREAS_PCT",
    "SWEEP_POSITIONS",
    "build_synthetic_area_position_sweep",
    "CDNET_STATIC",
    "CDNET_HARD_SHADOW",
    "CDNET_OUTSIDE_ROI",
    "CDNET_UNKNOWN_MOTION",
    "CDNET_MOTION",
    "download_cdnet_sequence",
    "calibrate_cdnet_pixel_threshold",
    "build_cdnet_frame_pairs",
    "OVO_READOUT_TASKS",
    "OVO_SPATIAL_TASKS",
    "download_ovo_annotations",
    "stream_ovo_bench_subset",
    "load_ovo_bench_pairs",
]
