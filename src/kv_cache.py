"""Version-resilient Hugging Face DynamicCache utilities (transformers 4.49 - 4.57+)."""

from __future__ import annotations

from typing import Sequence

import torch
from transformers.cache_utils import DynamicCache


def cache_num_layers(cache: DynamicCache) -> int:
    """Return the number of populated layers in a DynamicCache or legacy tuple cache."""
    if isinstance(cache, (tuple, list)):
        return len(cache)
    if hasattr(cache, "layers"):
        return len(cache.layers)
    if hasattr(cache, "key_cache"):
        return len(cache.key_cache)
    return len(cache)


def get_layer_kv(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (key_states, value_states) of shape [B, H_kv, S, D_head] for a given layer."""
    if isinstance(cache, (tuple, list)):
        k, v = cache[layer_idx]
        return k, v
    if hasattr(cache, "layers") and layer_idx < len(cache.layers):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    if hasattr(cache, "key_cache"):
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    return cache[layer_idx]


def extract_kv_list(cache: DynamicCache, clone: bool = True, to_cpu: bool = False) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract a plain list of (K, V) tensors per layer, detached from cache mutation."""
    num_layers = cache_num_layers(cache)
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for layer_idx in range(num_layers):
        k, v = get_layer_kv(cache, layer_idx)
        if clone:
            k = k.detach().clone()
            v = v.detach().clone()
        if to_cpu:
            k = k.cpu()
            v = v.cpu()
        out.append((k, v))
    return out


def build_dynamic_cache(
    kv_list: Sequence[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device | str | None = None,
    config=None,
) -> DynamicCache:
    """Construct a fresh DynamicCache populated with cloned (K, V) tensors.

    Uses `cache.update(...)` which works identically across transformers 4.49 through 4.57+.
    """
    try:
        cache = DynamicCache(config=config) if config is not None else DynamicCache()
    except TypeError:
        # Older transformers (<4.55) DynamicCache() does not accept `config` kwarg.
        cache = DynamicCache()

    for layer_idx, (k, v) in enumerate(kv_list):
        k_t = k.detach().clone()
        v_t = v.detach().clone()
        if device is not None:
            k_t = k_t.to(device)
            v_t = v_t.to(device)
        cache.update(k_t, v_t, layer_idx=layer_idx)
    return cache


def slice_prefix_kv(
    kv_list: Sequence[tuple[torch.Tensor, torch.Tensor]],
    prefix_len: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Slice every layer's (K, V) to sequence positions [0, prefix_len)."""
    return [
        (k[:, :, :prefix_len, :].detach().clone(), v[:, :, :prefix_len, :].detach().clone())
        for k, v in kv_list
    ]


def splice_visual_kv_prefix(
    kv_frame1: Sequence[tuple[torch.Tensor, torch.Tensor]],
    kv_frame2: Sequence[tuple[torch.Tensor, torch.Tensor]],
    vis_indices: torch.Tensor,
    refresh_mask_c: torch.Tensor,
    prefix_len: int,
    device: torch.device | str | None = None,
    config=None,
) -> DynamicCache:
    """Build a prefix DynamicCache [0, prefix_len) with selective visual KV refresh.

    - Non-visual prefix tokens (< vis_start) are copied from `kv_frame2` (identical to Frame 1).
    - Visual tokens `i in C` (`refresh_mask_c[i] == True`) receive fresh Frame 2 K/V (`kv_frame2`).
    - Visual tokens `i in U` (`refresh_mask_c[i] == False`) keep cached Frame 1 K/V (`kv_frame1`).

    Args:
        kv_frame1: Per-layer (K, V) from Frame 1 prefill.
        kv_frame2: Per-layer (K, V) from Frame 2 fresh prefill (Pass 1).
        vis_indices: 1D LongTensor of visual token positions in the sequence, length N_vis.
        refresh_mask_c: 1D BoolTensor of length N_vis; True => Direct (C, refreshed), False => Indirect (U, cached).
        prefix_len: Prefix cutoff index (typically vis_end = vis_indices[-1] + 1).
    """
    if len(kv_frame1) != len(kv_frame2):
        raise ValueError(f"Layer count mismatch: {len(kv_frame1)} vs {len(kv_frame2)}")
    if vis_indices.ndim != 1 or refresh_mask_c.ndim != 1:
        raise ValueError("vis_indices and refresh_mask_c must be 1D tensors.")
    if vis_indices.numel() != refresh_mask_c.numel():
        raise ValueError(
            f"Visual index length ({vis_indices.numel()}) != refresh_mask_c length ({refresh_mask_c.numel()})"
        )
    if int(vis_indices.max().item()) >= prefix_len:
        raise ValueError(f"vis_indices max ({int(vis_indices.max().item())}) must be < prefix_len ({prefix_len})")

    refresh_seq_indices = vis_indices[refresh_mask_c]
    cached_seq_indices = vis_indices[~refresh_mask_c]

    spliced: list[tuple[torch.Tensor, torch.Tensor]] = []
    for (k1, v1), (k2, v2) in zip(kv_frame1, kv_frame2):
        k_out = k2[:, :, :prefix_len, :].detach().clone()
        v_out = v2[:, :, :prefix_len, :].detach().clone()
        if cached_seq_indices.numel() > 0:
            idx_u = cached_seq_indices.to(k_out.device)
            k_out[:, :, idx_u, :] = k1[:, :, idx_u, :].to(k_out.device, dtype=k_out.dtype)
            v_out[:, :, idx_u, :] = v1[:, :, idx_u, :].to(v_out.device, dtype=v_out.dtype)
        # Tokens in C already come from k2/v2, assert alignment explicitly when needed
        if refresh_seq_indices.numel() > 0:
            idx_c = refresh_seq_indices.to(k_out.device)
            k_out[:, :, idx_c, :] = k2[:, :, idx_c, :].to(k_out.device, dtype=k_out.dtype)
            v_out[:, :, idx_c, :] = v2[:, :, idx_c, :].to(v_out.device, dtype=v_out.dtype)
        spliced.append((k_out, v_out))

    return build_dynamic_cache(spliced, device=device, config=config)
