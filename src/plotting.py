"""Publication-quality plotting for RQ1 JSONL outputs.

Generates:
  (a) fig_a_dl_vs_il_layers.png        : D^l vs. I^l across LLM layers (+ indirect share curve & Layer-0 marker)
  (b) fig_b_indirect_share_breakdown.png: Indirect share by changed-area bucket and question type
  (c) fig_c_answer_flip_rate.png       : Pass 3 (C-refresh isolation) vs. Pass 2 (full reuse) answer flip rates
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_jsonl_records(jsonl_paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for p in jsonl_paths:
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"JSONL results file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def _change_bucket(rec: dict[str, Any]) -> str:
    if rec.get("is_identical_control"):
        return "0% (control)"
    exp = rec.get("expected_change_pct")
    if exp is not None:
        return f"~{int(round(float(exp)))}%"
    frac = 100.0 * float(rec.get("changed_token_fraction", 0.0))
    if frac < 10.0:
        return "<10%"
    if frac < 30.0:
        return "10-30%"
    return ">=30%"


def _build_layer_df(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for rec in records:
        bucket = _change_bucket(rec)
        for layer_entry in rec["layers"]:
            rows.append(
                {
                    "pair_id": rec["pair_id"],
                    "model_family": rec["model_family"],
                    "question_type": rec["question_type"],
                    "is_identical_control": bool(rec.get("is_identical_control", False)),
                    "change_bucket": bucket,
                    "changed_token_fraction": float(rec["changed_token_fraction"]),
                    "layer": int(layer_entry["layer"]),
                    "D_l": float(layer_entry["D_l"]),
                    "I_l": float(layer_entry["I_l"]),
                    "indirect_share": layer_entry["indirect_share"],
                    "last_token_indirect_share": layer_entry["last_token"]["indirect_share"],
                    "layer0_indirect_share": rec["layer0_drift"]["indirect_share_unweighted"],
                }
            )
    return pd.DataFrame(rows)


def plot_dl_vs_il_across_layers(records: list[dict[str, Any]], output_path: Path) -> Path:
    """Plot (a): D^l vs I^l magnitude and Indirect Share I^l/(D^l+I^l) across LLM layers."""
    df = _build_layer_df(records)
    non_ctrl = df[~df["is_identical_control"]].copy()
    if non_ctrl.empty:
        non_ctrl = df.copy()

    grouped = non_ctrl.groupby("layer", as_index=False).agg(
        D_mean=("D_l", "mean"),
        D_std=("D_l", "std"),
        I_mean=("I_l", "mean"),
        I_std=("I_l", "std"),
        share_mean=("indirect_share", "mean"),
        share_std=("indirect_share", "std"),
        last_share_mean=("last_token_indirect_share", "mean"),
    )
    grouped["D_std"] = grouped["D_std"].fillna(0.0)
    grouped["I_std"] = grouped["I_std"].fillna(0.0)
    grouped["share_std"] = grouped["share_std"].fillna(0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=150)

    layers = grouped["layer"].to_numpy()
    ax1.plot(layers, grouped["D_mean"], marker="o", markersize=3.5, color="#d62728", label=r"Direct $D^l = \sum_{i\in C} a_i \delta_i$")
    ax1.fill_between(
        layers,
        np.maximum(0.0, grouped["D_mean"] - grouped["D_std"]),
        grouped["D_mean"] + grouped["D_std"],
        color="#d62728",
        alpha=0.16,
    )
    ax1.plot(layers, grouped["I_mean"], marker="s", markersize=3.5, color="#1f77b4", label=r"Indirect $I^l = \sum_{i\in U} a_i \delta_i$")
    ax1.fill_between(
        layers,
        np.maximum(0.0, grouped["I_mean"] - grouped["I_std"]),
        grouped["I_mean"] + grouped["I_std"],
        color="#1f77b4",
        alpha=0.16,
    )
    ax1.set_title(r"(a1) Direct ($D^l$) vs. Indirect ($I^l$) Staleness by Layer")
    ax1.set_xlabel("LLM Layer $l$")
    ax1.set_ylabel("Eq. (1) Attention-Weighted Drift")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=8.5)

    # Panel 2: Indirect share across layers + Layer-0 unweighted embedding share marker
    ax2.plot(
        layers,
        grouped["share_mean"],
        marker="o",
        markersize=3.5,
        color="#2ca02c",
        label=r"Indirect Share $I^l / (D^l + I^l)$ (question mean)",
    )
    ax2.fill_between(
        layers,
        np.clip(grouped["share_mean"] - grouped["share_std"], 0.0, 1.0),
        np.clip(grouped["share_mean"] + grouped["share_std"], 0.0, 1.0),
        color="#2ca02c",
        alpha=0.16,
    )
    ax2.plot(
        layers,
        grouped["last_share_mean"],
        linestyle="--",
        color="#9467bd",
        alpha=0.85,
        label="Indirect Share (last prompt token)",
    )
    l0_vals = non_ctrl.drop_duplicates("pair_id")["layer0_indirect_share"].dropna()
    if not l0_vals.empty:
        ax2.axhline(
            float(l0_vals.mean()),
            color="#ff7f0e",
            linestyle=":",
            linewidth=1.6,
            label=f"Layer-0 ViT Embed Share (unweighted = {float(l0_vals.mean()):.2f})",
        )
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_title("(a2) Indirect Share Across Depth")
    ax2.set_xlabel("LLM Layer $l$")
    ax2.set_ylabel(r"$I^l / (D^l + I^l)$")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=8.0, loc="best")

    model_label = ", ".join(sorted({r["model_id"] for r in records}))
    fig.suptitle(f"RQ1 Layer-Wise Staleness Decomposition — {model_label}", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_indirect_share_breakdown(records: list[dict[str, Any]], output_path: Path) -> Path:
    """Plot (b): Mean indirect share by changed-area bucket and by question type."""
    df = _build_layer_df(records)
    non_ctrl = df[~df["is_identical_control"]].dropna(subset=["indirect_share"]).copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=150)

    if non_ctrl.empty:
        for ax in (ax1, ax2):
            ax.text(0.5, 0.5, "No non-control records", ha="center", va="center")
    else:
        # Left: by change size bucket (sort numerically by mean changed_token_fraction)
        by_size = (
            non_ctrl.groupby("change_bucket", as_index=False)
            .agg(
                share_mean=("indirect_share", "mean"),
                share_std=("indirect_share", "std"),
                sort_key=("changed_token_fraction", "mean"),
                n_pairs=("pair_id", "nunique"),
            )
            .sort_values("sort_key")
        )
        by_size["share_std"] = by_size["share_std"].fillna(0.0)
        x = np.arange(len(by_size))
        bars1 = ax1.bar(
            x,
            by_size["share_mean"],
            yerr=by_size["share_std"],
            capsize=4,
            color="#3b82f6",
            alpha=0.85,
            edgecolor="#1e3a8a",
        )
        ax1.set_xticks(x)
        ax1.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(by_size["change_bucket"], by_size["n_pairs"])])
        ax1.set_ylim(0.0, 1.08)
        ax1.set_ylabel(r"Mean Indirect Share $I^l / (D^l + I^l)$")
        ax1.set_title("(b1) Indirect Share by Changed Area")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
        for bar, val, err in zip(bars1, by_size["share_mean"], by_size["share_std"]):
            ax1.text(bar.get_x() + bar.get_width() / 2, min(1.03, val + err + 0.025), f"{val:.2f}", ha="center", va="bottom", fontsize=9)

        # Right: by question type
        by_q = non_ctrl.groupby("question_type", as_index=False).agg(
            share_mean=("indirect_share", "mean"),
            share_std=("indirect_share", "std"),
            n_pairs=("pair_id", "nunique"),
        )
        by_q["share_std"] = by_q["share_std"].fillna(0.0)
        x2 = np.arange(len(by_q))
        colors = ["#10b981", "#f59e0b", "#6366f1", "#ec4899"][: len(by_q)]
        bars2 = ax2.bar(
            x2,
            by_q["share_mean"],
            yerr=by_q["share_std"],
            capsize=4,
            color=colors,
            alpha=0.85,
            edgecolor="#1f2937",
        )
        ax2.set_xticks(x2)
        ax2.set_xticklabels([f"{q}\n(n={n})" for q, n in zip(by_q["question_type"], by_q["n_pairs"])])
        ax2.set_ylim(0.0, 1.08)
        ax2.set_ylabel(r"Mean Indirect Share $I^l / (D^l + I^l)$")
        ax2.set_title("(b2) Indirect Share by Question Type")
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        for bar, val, err in zip(bars2, by_q["share_mean"], by_q["share_std"]):
            ax2.text(bar.get_x() + bar.get_width() / 2, min(1.03, val + err + 0.025), f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    fig.suptitle("RQ1 Indirect Share Breakdown", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_answer_flip_rates(records: list[dict[str, Any]], output_path: Path) -> Path:
    """Plot (c): Answer flip rate in Pass 3 (C-refreshed, U-stale) vs. Pass 2 (full reuse)."""
    pair_rows = [
        {
            "pair_id": r["pair_id"],
            "change_bucket": _change_bucket(r),
            "sort_key": -1.0 if r.get("is_identical_control") else float(r["changed_token_fraction"]),
            "question_type": r["question_type"],
            "pass2_flipped": int(bool(r["pass2_flipped"])),
            "pass3_flipped": int(bool(r["answer_flipped"])),
        }
        for r in records
    ]
    pdf = pd.DataFrame(pair_rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.5), dpi=150)

    # Left: Flip rate by changed-area bucket
    by_size = (
        pdf.groupby("change_bucket", as_index=False)
        .agg(
            p2_rate=("pass2_flipped", "mean"),
            p3_rate=("pass3_flipped", "mean"),
            p2_cnt=("pass2_flipped", "sum"),
            p3_cnt=("pass3_flipped", "sum"),
            n=("pair_id", "count"),
            sort_key=("sort_key", "mean"),
        )
        .sort_values("sort_key")
    )
    x = np.arange(len(by_size))
    w = 0.36
    b2 = ax1.bar(x - w / 2, 100.0 * by_size["p2_rate"], width=w, color="#ef4444", alpha=0.82, label="Pass 2 (Full Reuse: D + I)")
    b3 = ax1.bar(x + w / 2, 100.0 * by_size["p3_rate"], width=w, color="#2563eb", alpha=0.88, label="Pass 3 (C Refreshed: I only)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(by_size["change_bucket"], by_size["n"])])
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Answer Flip Rate (%)")
    ax1.set_title("(c1) Answer Flip Rate by Changed Area")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=8.5)
    for bar, k, n in zip(b2, by_size["p2_cnt"], by_size["n"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f"{k}/{n}", ha="center", va="bottom", fontsize=8)
    for bar, k, n in zip(b3, by_size["p3_cnt"], by_size["n"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f"{k}/{n}", ha="center", va="bottom", fontsize=8)

    # Right: Flip rate by question type (excluding identical control)
    non_ctrl = pdf[pdf["sort_key"] >= 0.0]
    if non_ctrl.empty:
        non_ctrl = pdf
    by_q = non_ctrl.groupby("question_type", as_index=False).agg(
        p2_rate=("pass2_flipped", "mean"),
        p3_rate=("pass3_flipped", "mean"),
        p2_cnt=("pass2_flipped", "sum"),
        p3_cnt=("pass3_flipped", "sum"),
        n=("pair_id", "count"),
    )
    x2 = np.arange(len(by_q))
    b2q = ax2.bar(x2 - w / 2, 100.0 * by_q["p2_rate"], width=w, color="#ef4444", alpha=0.82, label="Pass 2 (Full Reuse)")
    b3q = ax2.bar(x2 + w / 2, 100.0 * by_q["p3_rate"], width=w, color="#2563eb", alpha=0.88, label="Pass 3 (C Refreshed: I only)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{q}\n(n={n})" for q, n in zip(by_q["question_type"], by_q["n"])])
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Answer Flip Rate (%)")
    ax2.set_title("(c2) Answer Flip Rate by Question Type (non-control)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=8.5)
    for bar, k, n in zip(b2q, by_q["p2_cnt"], by_q["n"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f"{k}/{n}", ha="center", va="bottom", fontsize=8)
    for bar, k, n in zip(b3q, by_q["p3_cnt"], by_q["n"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2.0, f"{k}/{n}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("RQ1 Answer Flip Rate — Direct+Indirect (Pass 2) vs. Indirect-Only (Pass 3)", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_causal_position_sweep(records: Sequence[dict[str, Any]], output_path: Path) -> Optional[Path]:
    """Plot (e): Causal-mask directionality across area (5-60%) for top_left vs center vs bottom_right edits."""
    rows = []
    for r in records:
        if r.get("is_identical_control", False):
            continue
        pos = (r.get("metadata") or {}).get("edit_position")
        if pos not in ("top_left", "center", "bottom_right"):
            continue
        layers = r["layers"]
        n_l = len(layers)
        deep = layers[(2 * n_l) // 3 :]
        w0 = layers[0]["indirect_share"]
        w_deep_vals = [m["indirect_share"] for m in deep if m["indirect_share"] is not None]
        w_deep = float(np.mean(w_deep_vals)) if w_deep_vals else np.nan
        dv_ratios = [m["delta_v_mean_U"] / m["delta_v_mean_C"] for m in layers if m["delta_v_mean_C"] > 1e-12]
        rows.append(
            {
                "area_pct": float(r.get("expected_change_pct") or round(100.0 * r["changed_token_fraction"], 1)),
                "position": pos,
                "mean_indirect_share": r["mean_indirect_share"],
                "delta_w_llm_added": (w_deep - w0) if (w0 is not None and not np.isnan(w_deep)) else np.nan,
                "mean_dv_uc_ratio": float(np.mean(dv_ratios)) if dv_ratios else np.nan,
                "l0_uc_ratio": (
                    r["layer0_drift"]["mean_U"] / r["layer0_drift"]["mean_C"]
                    if r["layer0_drift"]["mean_C"] > 1e-12
                    else np.nan
                ),
            }
        )
    if not rows:
        return None

    df = pd.DataFrame(rows)
    pos_styles = {
        "top_left": ("#dc2626", "o", "top_left (early tokens -> high causal exposure)"),
        "center": ("#f59e0b", "s", "center (mid tokens)"),
        "bottom_right": ("#2563eb", "^", "bottom_right (late tokens -> low causal exposure)"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), dpi=150)
    panels = [
        ("mean_indirect_share", "(e1) Mean Indirect Share $I^l/(D^l+I^l)$", r"Mean $I^l / (D^l + I^l)$"),
        ("delta_w_llm_added", "(e2) LLM-Added Share (Deep $-$ Layer 0)", r"$\Delta$ Indirect Share (Deep $-$ L0)"),
        ("mean_dv_uc_ratio", r"(e3) Per-Token Drift Ratio ($\bar{\delta}_U^l / \bar{\delta}_C^l$)", r"Mean $\bar{\delta}_U^l / \bar{\delta}_C^l$"),
    ]
    for ax, (col, title, ylabel) in zip(axes, panels):
        for pos, (color, marker, label) in pos_styles.items():
            sub = df[df["position"] == pos].groupby("area_pct", as_index=False)[col].agg(["mean", "std"]).reset_index()
            if sub.empty:
                continue
            sub["std"] = sub["std"].fillna(0.0)
            ax.errorbar(
                sub["area_pct"],
                sub["mean"],
                yerr=sub["std"],
                marker=marker,
                color=color,
                capsize=3,
                linewidth=1.8,
                label=label,
            )
        if col == "delta_w_llm_added":
            ax.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel("Changed Area (%)")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True, fontsize=7.5, loc="best")

    model_label = ", ".join(sorted({r["model_id"] for r in records}))
    fig.suptitle(f"RQ1 Causal-Mask Position Sweep — {model_label}", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_rq1_plots(
    jsonl_paths: Sequence[str | Path],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Generate all RQ1 figures (a)-(c) plus causal-position figure (e) when position metadata is present."""
    records = load_jsonl_records(jsonl_paths)
    if not records:
        raise ValueError("No records found in the supplied JSONL file(s).")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {
        "dl_vs_il_layers": plot_dl_vs_il_across_layers(records, out / "fig_a_dl_vs_il_layers.png"),
        "indirect_share_breakdown": plot_indirect_share_breakdown(records, out / "fig_b_indirect_share_breakdown.png"),
        "answer_flip_rate": plot_answer_flip_rates(records, out / "fig_c_answer_flip_rate.png"),
    }
    pos_plot = plot_causal_position_sweep(records, out / "fig_e_causal_position_sweep.png")
    if pos_plot is not None:
        paths["causal_position_sweep"] = pos_plot
    return paths
