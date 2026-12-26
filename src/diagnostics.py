"""Diagnostic checks (Checks 1-3) for RQ1 JSONL logs.

Check 1: Identical-frame control verification (C empty, L0 ~ 0, D^l ~ 0, I^l ~ 0, no divergence).
Check 2: Per-token MEAN drift vs. weighted sums (separates |U| >> |C| volume effect from per-token drift).
Check 3: Layer-0 (pure ViT mixing, zero LLM self-attention) vs. LLM layers 1..L-1 newly added staleness.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .plotting import load_jsonl_records


def check1_identical_control(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Return exact numeric audit for all identical-frame control pairs."""
    rows: list[dict[str, Any]] = []
    for r in records:
        if not r.get("is_identical_control", False):
            continue
        layers = r["layers"]
        l0 = r["layer0_drift"]
        patch_max = max(r.get("patch_max_l1", [0.0])) if r.get("patch_max_l1") else 0.0
        patch_mean = max(r.get("patch_mean_l1", [0.0])) if r.get("patch_mean_l1") else 0.0
        rows.append(
            {
                "pair_id": r["pair_id"],
                "model_id": r["model_id"],
                "|C|": r["num_direct_C"],
                "|U|": r["num_indirect_U"],
                "max_patch_mean_l1": patch_mean,
                "max_patch_max_l1": patch_max,
                "L0_mean_all": l0["mean_all"],
                "L0_max_all": l0["max_all"],
                "max_delta_v": max(m["delta_v_max"] for m in layers),
                "max_D_l": max(m["D_l"] for m in layers),
                "max_I_l": max(m["I_l"] for m in layers),
                "P1_answer": r["pass1_answer"],
                "P2_answer": r["pass2_answer"],
                "P3_answer": r["pass3_answer"],
                "P2_flip": r["pass2_flipped"],
                "P3_flip": r["answer_flipped"],
                "P2_first_div": r["pass2_first_diverged_token_idx"],
                "P3_first_div": r["first_diverged_token_idx"],
            }
        )
    return pd.DataFrame(rows)


def check2_per_token_mean_vs_sum(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Compare per-token MEAN drift and per-token attention against weighted sums D^l and I^l."""
    rows: list[dict[str, Any]] = []
    for r in records:
        n_c = int(r["num_direct_C"])
        n_u = int(r["num_indirect_U"])
        layers = r["layers"]
        l0 = r["layer0_drift"]

        mean_D = float(np.mean([m["D_l"] for m in layers]))
        mean_I = float(np.mean([m["I_l"] for m in layers]))
        mean_dv_C = float(np.mean([m["delta_v_mean_C"] for m in layers]))
        mean_dv_U = float(np.mean([m["delta_v_mean_U"] for m in layers]))
        mean_attn_C = float(np.mean([m["attn_sum_C"] for m in layers]))
        mean_attn_U = float(np.mean([m["attn_sum_U"] for m in layers]))

        per_tok_D = (mean_D / n_c) if n_c > 0 else 0.0
        per_tok_I = (mean_I / n_u) if n_u > 0 else 0.0
        per_tok_attn_C = (mean_attn_C / n_c) if n_c > 0 else 0.0
        per_tok_attn_U = (mean_attn_U / n_u) if n_u > 0 else 0.0

        dv_ratio_U_over_C: Optional[float] = (mean_dv_U / mean_dv_C) if mean_dv_C > 1e-12 else None
        per_tok_weighted_ratio: Optional[float] = (per_tok_I / per_tok_D) if per_tok_D > 1e-12 else None
        attn_ratio_U_over_C: Optional[float] = (per_tok_attn_U / per_tok_attn_C) if per_tok_attn_C > 1e-12 else None
        l0_ratio_U_over_C: Optional[float] = (
            (l0["mean_U"] / l0["mean_C"]) if l0["mean_C"] > 1e-12 else None
        )

        rows.append(
            {
                "pair_id": r["pair_id"],
                "qtype": r["question_type"],
                "|C|": n_c,
                "|U|": n_u,
                "N_vis": r["num_vis_tokens"],
                # Layer-0 ViT per-token means
                "L0_mean_C": round(l0["mean_C"], 5),
                "L0_mean_U": round(l0["mean_U"], 5),
                "L0_U/C_ratio": None if l0_ratio_U_over_C is None else round(l0_ratio_U_over_C, 4),
                # LLM per-token mean unweighted value drift (averaged across layers)
                "LLM_dv_mean_C": round(mean_dv_C, 5),
                "LLM_dv_mean_U": round(mean_dv_U, 5),
                "LLM_dv_U/C_ratio": None if dv_ratio_U_over_C is None else round(dv_ratio_U_over_C, 4),
                # Per-token mean attention
                "attn_per_tok_C": round(per_tok_attn_C, 6),
                "attn_per_tok_U": round(per_tok_attn_U, 6),
                "attn_U/C_ratio": None if attn_ratio_U_over_C is None else round(attn_ratio_U_over_C, 4),
                # Weighted sums vs per-token weighted means
                "sum_D_l": round(mean_D, 5),
                "sum_I_l": round(mean_I, 5),
                "per_tok_D_l": round(per_tok_D, 6),
                "per_tok_I_l": round(per_tok_I, 6),
                "per_tok_I/D_ratio": None if per_tok_weighted_ratio is None else round(per_tok_weighted_ratio, 4),
                "weighted_ind_share": None if r["mean_indirect_share"] is None else round(r["mean_indirect_share"], 4),
            }
        )
    return pd.DataFrame(rows)


def check3_layer0_vs_llm_depth(records: Sequence[dict[str, Any]]) -> pd.DataFrame:
    """Quantify indirect staleness already present at Layer 0 (pure ViT) vs. newly added in LLM layers 1..L-1.

    Architectural fact for pre-norm decoder VLMs (Qwen2.5-VL, SmolVLM2/Llama):
    - In LLM layer 0, V_0 = W_V^(0) RMSNorm(e^(0)) is computed strictly token-wise BEFORE
      any LLM self-attention mixes tokens. Thus LLM layer 0 captures 100% ViT-originating
      drift in the exact Eq. (1) value space.
    - LLM layers 1..L-1 reflect ViT mixing PLUS cumulative causal LLM self-attention mixing.
    """
    rows: list[dict[str, Any]] = []
    for r in records:
        if r.get("is_identical_control", False):
            continue
        layers = r["layers"]
        n_layers = len(layers)
        l0_vit = r["layer0_drift"]
        m0 = layers[0]  # Pure ViT-projected V_0 (zero LLM attention mixing)

        t1 = max(1, n_layers // 3)
        t2 = max(t1 + 1, (2 * n_layers) // 3)
        early = layers[1:t1] if t1 > 1 else layers[1:2]
        mid = layers[t1:t2]
        deep = layers[t2:]
        post0 = layers[1:]

        def _avg(sub: list[dict[str, Any]], key: str) -> Optional[float]:
            vals = [m[key] for m in sub if m.get(key) is not None]
            return float(np.mean(vals)) if vals else None

        def _ratio_avg(sub: list[dict[str, Any]]) -> Optional[float]:
            vals = [
                m["delta_v_mean_U"] / m["delta_v_mean_C"]
                for m in sub
                if m["delta_v_mean_C"] > 1e-12
            ]
            return float(np.mean(vals)) if vals else None

        i0 = float(m0["I_l"])
        mean_i_post0 = float(np.mean([m["I_l"] for m in post0])) if post0 else i0
        peak_m = max(layers, key=lambda m: m["I_l"])

        share_l0_vit = l0_vit["indirect_share_unweighted"]
        share_llm0_unw = m0["delta_v_unweighted_indirect_share"]
        share_deep_unw = _avg(deep, "delta_v_unweighted_indirect_share")

        share_llm0_w = m0["indirect_share"]
        share_early_w = _avg(early, "indirect_share")
        share_mid_w = _avg(mid, "indirect_share")
        share_deep_w = _avg(deep, "indirect_share")

        dv_ratio_vit = (l0_vit["mean_U"] / l0_vit["mean_C"]) if l0_vit["mean_C"] > 1e-12 else None
        dv_ratio_llm0 = (m0["delta_v_mean_U"] / m0["delta_v_mean_C"]) if m0["delta_v_mean_C"] > 1e-12 else None
        dv_ratio_deep = _ratio_avg(deep)

        # Share of deep unweighted indirect share already present at LLM Layer 0 (pure ViT)
        vit_frac_of_deep_unw = (
            (share_llm0_unw / share_deep_unw)
            if (share_llm0_unw is not None and share_deep_unw is not None and share_deep_unw > 1e-12)
            else None
        )
        vit_frac_of_deep_w = (
            (share_llm0_w / share_deep_w)
            if (share_llm0_w is not None and share_deep_w is not None and share_deep_w > 1e-12)
            else None
        )
        # Absolute I^l growth factor from layer 0 (pure ViT) to mean(layers 1..L-1) and peak layer
        i_growth_mean = (mean_i_post0 / i0) if i0 > 1e-12 else None
        i_growth_peak = (float(peak_m["I_l"]) / i0) if i0 > 1e-12 else None

        rows.append(
            {
                "pair_id": r["pair_id"],
                "|C|/N": f"{r['num_direct_C']}/{r['num_vis_tokens']}",
                # Per-token drift ratio (U/C): shows whether LLM layers amplify per-token indirect drift relative to C
                "U/C_ViT_L0": None if dv_ratio_vit is None else round(dv_ratio_vit, 4),
                "U/C_LLM_0": None if dv_ratio_llm0 is None else round(dv_ratio_llm0, 4),
                "U/C_LLM_deep": None if dv_ratio_deep is None else round(dv_ratio_deep, 4),
                # Unweighted indirect share: Layer-0 ViT vs LLM-0 vs LLM-deep
                "unw_share_ViT_L0": None if share_l0_vit is None else round(share_l0_vit, 4),
                "unw_share_LLM_0": None if share_llm0_unw is None else round(share_llm0_unw, 4),
                "unw_share_LLM_deep": None if share_deep_unw is None else round(share_deep_unw, 4),
                "delta_unw_LLM_added": None
                if (share_deep_unw is None or share_llm0_unw is None)
                else round(share_deep_unw - share_llm0_unw, 4),
                # Weighted Eq.(1) indirect share across depth
                "w_share_LLM_0": None if share_llm0_w is None else round(share_llm0_w, 4),
                "w_share_early": None if share_early_w is None else round(share_early_w, 4),
                "w_share_mid": None if share_mid_w is None else round(share_mid_w, 4),
                "w_share_deep": None if share_deep_w is None else round(share_deep_w, 4),
                "delta_w_LLM_added": None
                if (share_deep_w is None or share_llm0_w is None)
                else round(share_deep_w - share_llm0_w, 4),
                # Absolute I^l magnitude: layer 0 (ViT-only) vs mean(1..L-1) vs peak
                "I_layer0_ViT": round(i0, 5),
                "I_mean_L1+": round(mean_i_post0, 5),
                "I_peak": round(float(peak_m["I_l"]), 5),
                "I_peak_layer": int(peak_m["layer"]),
                "I_mult_L1+/L0": None if i_growth_mean is None else round(i_growth_mean, 2),
                "I_mult_peak/L0": None if i_growth_peak is None else round(i_growth_peak, 2),
                "ViT_share_of_deep_unw": None if vit_frac_of_deep_unw is None else round(vit_frac_of_deep_unw, 3),
                "ViT_share_of_deep_w": None if vit_frac_of_deep_w is None else round(vit_frac_of_deep_w, 3),
            }
        )
    return pd.DataFrame(rows)


def plot_per_token_and_depth_growth(records: Sequence[dict[str, Any]], output_path: Path) -> Path:
    """Diagnostic Figure (d): Per-token mean drift (C vs U) and U/C ratio across LLM depth vs Layer-0 ViT."""
    non_ctrl = [r for r in records if not r.get("is_identical_control", False)]
    if not non_ctrl:
        non_ctrl = list(records)

    rows = []
    for r in non_ctrl:
        for m in r["layers"]:
            ratio = (m["delta_v_mean_U"] / m["delta_v_mean_C"]) if m["delta_v_mean_C"] > 1e-12 else np.nan
            rows.append(
                {
                    "pair_id": r["pair_id"],
                    "layer": int(m["layer"]),
                    "dv_C": float(m["delta_v_mean_C"]),
                    "dv_U": float(m["delta_v_mean_U"]),
                    "ratio_U_C": ratio,
                    "unw_share": m["delta_v_unweighted_indirect_share"],
                    "w_share": m["indirect_share"],
                }
            )
    df = pd.DataFrame(rows)
    g = df.groupby("layer", as_index=False).agg(
        dv_C_mean=("dv_C", "mean"),
        dv_C_std=("dv_C", "std"),
        dv_U_mean=("dv_U", "mean"),
        dv_U_std=("dv_U", "std"),
        ratio_mean=("ratio_U_C", "mean"),
        ratio_std=("ratio_U_C", "std"),
        unw_share_mean=("unw_share", "mean"),
        w_share_mean=("w_share", "mean"),
    ).fillna(0.0)

    l0_ratios = [
        r["layer0_drift"]["mean_U"] / r["layer0_drift"]["mean_C"]
        for r in non_ctrl
        if r["layer0_drift"]["mean_C"] > 1e-12
    ]
    mean_l0_ratio = float(np.mean(l0_ratios)) if l0_ratios else 0.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)
    layers = g["layer"].to_numpy()

    ax1.plot(layers, g["dv_C_mean"], marker="o", markersize=3.5, color="#d62728", label=r"Per-token mean $\bar{\delta}_C^l$ (Direct)")
    ax1.fill_between(layers, np.maximum(0.0, g["dv_C_mean"] - g["dv_C_std"]), g["dv_C_mean"] + g["dv_C_std"], color="#d62728", alpha=0.15)
    ax1.plot(layers, g["dv_U_mean"], marker="s", markersize=3.5, color="#1f77b4", label=r"Per-token mean $\bar{\delta}_U^l$ (Indirect)")
    ax1.fill_between(layers, np.maximum(0.0, g["dv_U_mean"] - g["dv_U_std"]), g["dv_U_mean"] + g["dv_U_std"], color="#1f77b4", alpha=0.15)
    ax1.set_title(r"(d1) Per-Token MEAN Value Drift ($\bar{\delta}_C^l$ vs. $\bar{\delta}_U^l$)")
    ax1.set_xlabel("LLM Layer $l$ (Layer 0 = pure ViT projection)")
    ax1.set_ylabel(r"Mean per-token $\|v_i^{(t)} - v_i^{(t-1)}\|_2$")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=8.5)

    ax2.plot(layers, g["ratio_mean"], marker="o", markersize=3.5, color="#7c3aed", label=r"LLM per-token ratio $\bar{\delta}_U^l / \bar{\delta}_C^l$")
    ax2.fill_between(layers, np.maximum(0.0, g["ratio_mean"] - g["ratio_std"]), g["ratio_mean"] + g["ratio_std"], color="#7c3aed", alpha=0.15)
    ax2.axhline(mean_l0_ratio, color="#f97316", linestyle=":", linewidth=1.8, label=f"Layer-0 ViT embed ratio U/C = {mean_l0_ratio:.3f}")
    ax2.axvline(0, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.set_title(r"(d2) Per-Token Indirect-to-Direct Ratio ($\bar{\delta}_U^l / \bar{\delta}_C^l$) vs. ViT Layer 0")
    ax2.set_xlabel("LLM Layer $l$ (0 = ViT only, 1+ = ViT + LLM mixing)")
    ax2.set_ylabel(r"$\bar{\delta}_U^l / \bar{\delta}_C^l$")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=8.5)

    model_label = ", ".join(sorted({r["model_id"] for r in non_ctrl}))
    fig.suptitle(f"RQ1 Diagnostic: Per-Token Drift & Layer-0 ViT vs. LLM Mixing — {model_label}", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_all_checks(
    jsonl_path: str | Path,
    plot_output_path: Optional[str | Path] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run Checks 1, 2, and 3 on a JSONL log and optionally render Figure (d)."""
    records = load_jsonl_records([jsonl_path])
    df1 = check1_identical_control(records)
    df2 = check2_per_token_mean_vs_sum(records)
    df3 = check3_layer0_vs_llm_depth(records)

    plot_path: Optional[Path] = None
    if plot_output_path is not None:
        plot_path = plot_per_token_and_depth_growth(records, Path(plot_output_path))

    if verbose:
        print("=" * 96)
        print(f"CHECK 1 — Identical-Frame Control Audit ({jsonl_path})")
        print("=" * 96)
        print(df1.to_string(index=False) if not df1.empty else "No identical-frame control pairs found.")

        print("\n" + "=" * 96)
        print("CHECK 2 — Per-Token MEAN Drift vs. Weighted Sums D^l / I^l (separates |U| volume from per-token drift)")
        print("=" * 96)
        cols2 = [
            "pair_id", "|C|", "|U|",
            "L0_mean_C", "L0_mean_U", "L0_U/C_ratio",
            "LLM_dv_mean_C", "LLM_dv_mean_U", "LLM_dv_U/C_ratio",
            "sum_D_l", "sum_I_l", "per_tok_D_l", "per_tok_I_l", "per_tok_I/D_ratio",
        ]
        print(df2[cols2].to_string(index=False))

        print("\n" + "=" * 96)
        print("CHECK 3 — Layer-0 (Pure ViT Mixing, Zero LLM Attention) vs. LLM Layers 1..L-1")
        print("=" * 96)
        cols3 = [
            "pair_id", "|C|/N",
            "U/C_ViT_L0", "U/C_LLM_0", "U/C_LLM_deep",
            "unw_share_ViT_L0", "unw_share_LLM_0", "unw_share_LLM_deep", "delta_unw_LLM_added",
            "w_share_LLM_0", "w_share_deep", "delta_w_LLM_added",
            "I_layer0_ViT", "I_mean_L1+", "I_peak", "I_peak_layer", "I_mult_L1+/L0",
        ]
        print(df3[cols3].to_string(index=False) if not df3.empty else "No non-control pairs found.")

    return {
        "check1_control": df1,
        "check2_per_token": df2,
        "check3_layer0_vs_llm": df3,
        "plot_path": plot_path,
    }
