"""Exact RQ1 staleness decomposition, layer-0 drift, and answer divergence metrics.

Exact Eq. (1) implementation under Grouped-Query Attention (GQA):
- At LLM layer l with H_q query heads and H_kv key/value heads (group size G = H_q // H_kv):
  - For each query head h mapped to KV head g(h) = h // G:
      delta_{i, g(h)}^l = || v_{i, g(h)}^{(t)} - v_{i, g(h)}^{(t-1)} ||_2
  - Attention weight a_{i, h}^l is taken from Pass 1 (full fresh prefill on Frame 2):
      - `question_mean` (primary, matches proposal Sec. 4): mean attention from user question tokens to visual token i
      - `last_prompt_token` (secondary): attention from final prompt token (S-1) to visual token i
  - Head-averaged Eq. (1) contribution for visual token i:
      c_i^l = (1 / H_q) * sum_{h=1}^{H_q} a_{i, h}^l * delta_{i, g(h)}^l
  - Direct & Indirect components:
      D^l = sum_{i in C} c_i^l
      I^l = sum_{i in U} c_i^l
      indirect_share^l = I^l / (D^l + I^l)  (None when D^l + I^l <= 1e-12, e.g. identical-frame control)
"""

from __future__ import annotations

import re
from typing import Any, Optional, Sequence

import numpy as np
import torch


_TRAILING_PUNCT_RE = re.compile(r"""[.,!?;:"'`]+$""")
_MULTISPACE_RE = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    """Normalize generated answer for flip comparison.

    Exact confirmed rule:
    lowercase, strip leading/trailing whitespace, collapse multiple spaces,
    and strip trailing punctuation.
    """
    s = text.lower().strip()
    s = _MULTISPACE_RE.sub(" ", s)
    s = _TRAILING_PUNCT_RE.sub("", s).strip()
    return s


def first_diverged_token_idx(ref_token_ids: Sequence[int], cmp_token_ids: Sequence[int]) -> int:
    """Return the first generated token index where `cmp_token_ids` diverges from `ref_token_ids`.

    Returns -1 if the token ID sequences are identical.
    """
    n_min = min(len(ref_token_ids), len(cmp_token_ids))
    for idx in range(n_min):
        if int(ref_token_ids[idx]) != int(cmp_token_ids[idx]):
            return idx
    if len(ref_token_ids) != len(cmp_token_ids):
        return n_min
    return -1


def compute_answer_comparison(
    pass1_answer: str,
    pass1_token_ids: Sequence[int],
    cmp_answer: str,
    cmp_token_ids: Sequence[int],
) -> dict[str, Any]:
    """Compare a candidate pass answer against Pass 1 (full fresh ground truth)."""
    norm_ref = normalize_answer(pass1_answer)
    norm_cmp = normalize_answer(cmp_answer)
    return {
        "normalized_ref": norm_ref,
        "normalized_cmp": norm_cmp,
        "answer_flipped": norm_cmp != norm_ref,
        "first_diverged_token_idx": first_diverged_token_idx(pass1_token_ids, cmp_token_ids),
    }


def assert_causal_attention_valid(
    attn_layer: torch.Tensor,
    query_indices: Sequence[int],
    atol: float = 1e-2,
) -> None:
    """Verify attention tensor shape [1, H_q, S, S], row-sum == 1.0, and causal upper-triangle == 0."""
    if attn_layer.ndim != 4 or attn_layer.shape[0] != 1:
        raise AssertionError(f"Expected attention shape [1, H_q, S, S], got {tuple(attn_layer.shape)}")
    _, _, q_len, k_len = attn_layer.shape
    if q_len != k_len:
        raise AssertionError(f"Expected square prefill attention [1, H_q, S, S], got {q_len}x{k_len}")

    attn_f32 = attn_layer[0].float()  # [H_q, S, S]
    q_idx = torch.tensor(list(query_indices), dtype=torch.long, device=attn_f32.device)
    rows = attn_f32[:, q_idx, :]  # [H_q, N_q, S]
    row_sums = rows.sum(dim=-1)
    max_err = float((row_sums - 1.0).abs().max().item())
    if max_err > atol:
        raise AssertionError(f"Attention row sums deviate from 1.0 by {max_err:.5f} (atol={atol})")
    if float(rows.min().item()) < -1e-5:
        raise AssertionError(f"Negative attention weights detected: min={float(rows.min().item())}")

    # Check causal masking on queried positions
    for q in query_indices:
        if q + 1 < k_len:
            future_mass = float(attn_f32[:, q, q + 1 :].abs().max().item())
            if future_mass > 1e-4:
                raise AssertionError(
                    f"Non-zero future attention at query_pos={q}: max future weight={future_mass:.6f}"
                )


def compute_layer0_embedding_drift(
    embeds_frame1: torch.Tensor,
    embeds_frame2: torch.Tensor,
    mask_c: np.ndarray,
    log_per_token: bool = True,
) -> dict[str, Any]:
    """Compute post-vision-projector layer-0 representation drift ||e_i^(t) - e_i^(t-1)||_2."""
    e1 = embeds_frame1.detach().float().cpu()
    e2 = embeds_frame2.detach().float().cpu()
    if e1.shape != e2.shape or e1.ndim != 2:
        raise AssertionError(f"Expected matching [N_vis, D_llm] embeddings, got {tuple(e1.shape)} vs {tuple(e2.shape)}")
    if e1.shape[0] != mask_c.size:
        raise AssertionError(f"Embedding count {e1.shape[0]} != mask_c length {mask_c.size}")

    delta_l2 = torch.linalg.vector_norm(e2 - e1, ord=2, dim=-1).numpy()  # [N_vis]
    mask_u = ~mask_c

    sum_c = float(delta_l2[mask_c].sum()) if mask_c.any() else 0.0
    sum_u = float(delta_l2[mask_u].sum()) if mask_u.any() else 0.0
    mean_c = float(delta_l2[mask_c].mean()) if mask_c.any() else 0.0
    mean_u = float(delta_l2[mask_u].mean()) if mask_u.any() else 0.0
    total = sum_c + sum_u
    indirect_share_unweighted: Optional[float] = (sum_u / total) if total > 1e-12 else None

    result: dict[str, Any] = {
        "sum_C": sum_c,
        "sum_U": sum_u,
        "mean_C": mean_c,
        "mean_U": mean_u,
        "mean_all": float(delta_l2.mean()),
        "max_all": float(delta_l2.max()) if delta_l2.size > 0 else 0.0,
        "indirect_share_unweighted": indirect_share_unweighted,
    }
    if log_per_token:
        result["per_token_l2"] = [round(float(x), 6) for x in delta_l2.tolist()]
    return result


def compute_layer_staleness(
    layer_idx: int,
    k_frame1: torch.Tensor,
    v_frame1: torch.Tensor,
    k_frame2: torch.Tensor,
    v_frame2: torch.Tensor,
    attn_layer_pass1: torch.Tensor,
    vis_indices: torch.Tensor,
    question_indices: Sequence[int],
    last_prompt_idx: int,
    mask_c: np.ndarray,
    strict_assertions: bool = True,
) -> dict[str, Any]:
    """Compute exact GQA-aware Eq. (1) D^l, I^l, and indirect share for one LLM layer.

    Args:
        k_frame1, v_frame1: [1, H_kv, S, D_head] from Frame 1 cache.
        k_frame2, v_frame2: [1, H_kv, S, D_head] from Pass 1 (Frame 2 fresh).
        attn_layer_pass1: [1, H_q, S, S] eager attention weights from Pass 1.
        vis_indices: 1D LongTensor of visual token positions (length N_vis).
        question_indices: Sequence of prompt token indices for user question tokens.
        last_prompt_idx: Index of final prompt token (typically S - 1).
        mask_c: 1D bool numpy array (length N_vis), True for C (Direct), False for U (Indirect).
    """
    if strict_assertions:
        check_q = list(dict.fromkeys([*question_indices, last_prompt_idx]))
        assert_causal_attention_valid(attn_layer_pass1, check_q)

    vis_idx_dev = vis_indices.to(v_frame2.device)
    v1 = v_frame1[0, :, vis_idx_dev, :].detach().float()  # [H_kv, N_vis, D_head]
    v2 = v_frame2[0, :, vis_idx_dev, :].detach().float()
    k1 = k_frame1[0, :, vis_idx_dev, :].detach().float()
    k2 = k_frame2[0, :, vis_idx_dev, :].detach().float()

    if v1.shape != v2.shape:
        raise AssertionError(f"Layer {layer_idx}: V shape mismatch {tuple(v1.shape)} vs {tuple(v2.shape)}")

    h_kv, n_vis, _ = v2.shape
    h_q = int(attn_layer_pass1.shape[1])
    if h_q % h_kv != 0:
        raise AssertionError(f"Layer {layer_idx}: H_q={h_q} not divisible by H_kv={h_kv}")
    if n_vis != mask_c.size:
        raise AssertionError(f"Layer {layer_idx}: N_vis={n_vis} != mask_c length {mask_c.size}")

    group_size = h_q // h_kv

    # Per-KV-head L2 drift -> [H_kv, N_vis]
    delta_v_kv = torch.linalg.vector_norm(v2 - v1, ord=2, dim=-1)
    delta_k_kv = torch.linalg.vector_norm(k2 - k1, ord=2, dim=-1)

    # Map KV heads to query heads for exact GQA head alignment -> [H_q, N_vis]
    delta_v_q = delta_v_kv.repeat_interleave(group_size, dim=0)
    delta_k_q = delta_k_kv.repeat_interleave(group_size, dim=0)

    attn_dev = attn_layer_pass1.device
    vis_idx_attn = vis_indices.to(attn_dev)
    q_idx_t = torch.tensor(list(question_indices), dtype=torch.long, device=attn_dev)

    # Attention shapes -> [H_q, N_vis]
    a_question_mean = attn_layer_pass1[0, :, q_idx_t, :][:, :, vis_idx_attn].float().mean(dim=1).to(delta_v_q.device)
    a_last_token = attn_layer_pass1[0, :, last_prompt_idx, vis_idx_attn].float().to(delta_v_q.device)

    mask_c_t = torch.from_numpy(mask_c).to(delta_v_q.device)
    mask_u_t = ~mask_c_t

    def _decompose(a_mat: torch.Tensor, d_mat: torch.Tensor) -> dict[str, Optional[float]]:
        # Exact Eq. (1) head-averaged contribution per visual token: (1/H_q) sum_h a_{i,h} delta_{i,g(h)}
        contrib = (a_mat * d_mat).mean(dim=0)  # [N_vis]
        a_mean = a_mat.mean(dim=0)  # [N_vis]

        d_val = float(contrib[mask_c_t].sum().item()) if mask_c_t.any() else 0.0
        i_val = float(contrib[mask_u_t].sum().item()) if mask_u_t.any() else 0.0
        tot = d_val + i_val
        ind_share: Optional[float] = (i_val / tot) if tot > 1e-12 else None

        attn_c = float(a_mean[mask_c_t].sum().item()) if mask_c_t.any() else 0.0
        attn_u = float(a_mean[mask_u_t].sum().item()) if mask_u_t.any() else 0.0
        return {
            "D_l": d_val,
            "I_l": i_val,
            "total": tot,
            "indirect_share": ind_share,
            "attn_sum_C": attn_c,
            "attn_sum_U": attn_u,
            "attn_vis_mass": attn_c + attn_u,
        }

    # Primary metric (question_mean) + Secondary metric (last_prompt_token)
    q_stats = _decompose(a_question_mean, delta_v_q)
    last_stats = _decompose(a_last_token, delta_v_q)
    # Key drift diagnostic (question_mean)
    k_q_stats = _decompose(a_question_mean, delta_k_q)

    # Unweighted value & key drift across C vs U (helps isolate attention suppression vs raw drift)
    delta_v_mean_h = delta_v_kv.mean(dim=0)  # [N_vis]
    delta_k_mean_h = delta_k_kv.mean(dim=0)  # [N_vis]
    unw_sum_c = float(delta_v_mean_h[mask_c_t].sum().item()) if mask_c_t.any() else 0.0
    unw_sum_u = float(delta_v_mean_h[mask_u_t].sum().item()) if mask_u_t.any() else 0.0
    unw_tot = unw_sum_c + unw_sum_u

    return {
        "layer": int(layer_idx),
        # Primary Eq. (1) fields (question-token attention, value drift)
        "D_l": q_stats["D_l"],
        "I_l": q_stats["I_l"],
        "total": q_stats["total"],
        "indirect_share": q_stats["indirect_share"],
        "attn_sum_C": q_stats["attn_sum_C"],
        "attn_sum_U": q_stats["attn_sum_U"],
        "attn_vis_mass": q_stats["attn_vis_mass"],
        # Secondary Eq. (1) fields (last prompt token attention, value drift)
        "last_token": last_stats,
        # Key-drift diagnostic (question-token attention)
        "key_drift": {
            "D_l_k": k_q_stats["D_l"],
            "I_l_k": k_q_stats["I_l"],
            "indirect_share_k": k_q_stats["indirect_share"],
        },
        # Unweighted drift diagnostics
        "delta_v_mean_C": float(delta_v_mean_h[mask_c_t].mean().item()) if mask_c_t.any() else 0.0,
        "delta_v_mean_U": float(delta_v_mean_h[mask_u_t].mean().item()) if mask_u_t.any() else 0.0,
        "delta_v_max": float(delta_v_mean_h.max().item()) if n_vis > 0 else 0.0,
        "delta_v_unweighted_indirect_share": (unw_sum_u / unw_tot) if unw_tot > 1e-12 else None,
        "delta_k_mean_C": float(delta_k_mean_h[mask_c_t].mean().item()) if mask_c_t.any() else 0.0,
        "delta_k_mean_U": float(delta_k_mean_h[mask_u_t].mean().item()) if mask_u_t.any() else 0.0,
    }
