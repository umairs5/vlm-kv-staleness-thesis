"""Resumable 3-pass RQ1 experiment runner with atomic JSONL & Parquet checkpointing."""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
import os
from pathlib import Path
import time
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
from PIL import Image
import torch

from .config import RQ1Config
from .kv_cache import splice_visual_kv_prefix
from .masks import compute_patch_change_mask, save_debug_mask_overlay
from .metrics import (
    compute_answer_comparison,
    compute_layer0_embedding_drift,
    compute_layer_staleness,
)
from .models.base import BaseVLMAdapter


@dataclass
class FramePairSample:
    """One evaluation item `(Frame_1, Frame_2, question)` for RQ1."""

    pair_id: str
    frame1: Image.Image
    frame2: Image.Image
    question: str
    question_type: str  # e.g. "readout" or "spatial"
    dataset: str = "synthetic"
    expected_change_pct: Optional[float] = None
    is_identical_control: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def load_completed_pair_ids(jsonl_path: Path) -> set[str]:
    """Read already-checkpointed `pair_id` values so Colab disconnects resume cleanly."""
    completed: set[str] = set()
    if not jsonl_path.exists():
        return completed
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "pair_id" in rec:
                    completed.add(str(rec["pair_id"]))
            except json.JSONDecodeError:
                # Ignore any partial trailing line from an abrupt disconnect
                continue
    return completed


def append_jsonl_atomic(jsonl_path: Path, record: dict[str, Any]) -> None:
    """Append one record to JSONL and flush + fsync to disk."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, ensure_ascii=False) + "\n"
    with jsonl_path.open("a", encoding="utf-8") as fh:
        fh.write(payload)
        fh.flush()
        os.fsync(fh.fileno())


def export_jsonl_to_parquet(jsonl_path: Path, parquet_path: Path) -> Path:
    """Flatten per-pair JSONL records into a per-layer Parquet table for fast analysis."""
    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            base = {
                "pair_id": rec["pair_id"],
                "model_id": rec["model_id"],
                "model_family": rec["model_family"],
                "dataset": rec["dataset"],
                "question_type": rec["question_type"],
                "is_identical_control": rec["is_identical_control"],
                "expected_change_pct": rec.get("expected_change_pct"),
                "changed_pixel_fraction": rec["changed_pixel_fraction"],
                "changed_token_fraction": rec["changed_token_fraction"],
                "num_vis_tokens": rec["num_vis_tokens"],
                "num_direct_C": rec["num_direct_C"],
                "num_indirect_U": rec["num_indirect_U"],
                "pixel_threshold": rec["pixel_threshold"],
                "layer0_mean_C": rec["layer0_drift"]["mean_C"],
                "layer0_mean_U": rec["layer0_drift"]["mean_U"],
                "layer0_indirect_share": rec["layer0_drift"]["indirect_share_unweighted"],
                "pass1_answer": rec["pass1_answer"],
                "pass2_answer": rec["pass2_answer"],
                "pass3_answer": rec["pass3_answer"],
                "pass2_flipped": rec["pass2_flipped"],
                "pass2_first_diverged_token_idx": rec["pass2_first_diverged_token_idx"],
                "answer_flipped": rec["answer_flipped"],
                "first_diverged_token_idx": rec["first_diverged_token_idx"],
            }
            for layer_entry in rec["layers"]:
                row = dict(base)
                row.update(
                    {
                        "layer": layer_entry["layer"],
                        "D_l": layer_entry["D_l"],
                        "I_l": layer_entry["I_l"],
                        "total": layer_entry["total"],
                        "indirect_share": layer_entry["indirect_share"],
                        "attn_sum_C": layer_entry["attn_sum_C"],
                        "attn_sum_U": layer_entry["attn_sum_U"],
                        "attn_vis_mass": layer_entry["attn_vis_mass"],
                        "last_token_D_l": layer_entry["last_token"]["D_l"],
                        "last_token_I_l": layer_entry["last_token"]["I_l"],
                        "last_token_indirect_share": layer_entry["last_token"]["indirect_share"],
                        "delta_v_mean_C": layer_entry["delta_v_mean_C"],
                        "delta_v_mean_U": layer_entry["delta_v_mean_U"],
                        "delta_v_max": layer_entry["delta_v_max"],
                        "delta_v_unweighted_indirect_share": layer_entry["delta_v_unweighted_indirect_share"],
                    }
                )
                rows.append(row)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pylist(rows)
        pq.write_table(table, parquet_path)
    except ImportError:
        df = pd.DataFrame(rows)
        df.to_parquet(parquet_path, index=False)
    return parquet_path


class RQ1Runner:
    """Executes the 3-pass RQ1 protocol with strict sanity assertions and resumable logging."""

    def __init__(self, adapter: BaseVLMAdapter, config: RQ1Config):
        self.adapter = adapter
        self.config = config
        self.jsonl_path = Path(config.output_dir) / f"{config.run_name}.jsonl"
        self.parquet_path = Path(config.output_dir) / f"{config.run_name}_layers.parquet"

    def evaluate_pair(self, sample: FramePairSample) -> dict[str, Any]:
        """Run Frame-1 cache extraction + Pass 1 (Fresh) + Pass 2 (Full Reuse) + Pass 3 (C-Refresh Isolation)."""
        t0 = time.perf_counter()

        # Prepare prompts on strictly fixed grids
        prep_f1 = self.adapter.prepare_prompt(sample.frame1, sample.question)
        prep_f2 = self.adapter.prepare_prompt(sample.frame2, sample.question)

        # Strict alignment assertions between Frame 1 and Frame 2
        if prep_f1.seq_len != prep_f2.seq_len:
            raise AssertionError(f"{sample.pair_id}: seq_len mismatch ({prep_f1.seq_len} vs {prep_f2.seq_len})")
        if not torch.equal(prep_f1.vis_indices, prep_f2.vis_indices):
            raise AssertionError(f"{sample.pair_id}: visual token indices not 1-to-1 aligned across frames!")
        if not torch.equal(prep_f1.inputs["input_ids"], prep_f2.inputs["input_ids"]):
            raise AssertionError(f"{sample.pair_id}: input_ids differ between Frame 1 and Frame 2!")
        if prep_f1.grid_spec != prep_f2.grid_spec:
            raise AssertionError(f"{sample.pair_id}: grid_spec mismatch ({prep_f1.grid_spec} vs {prep_f2.grid_spec})")

        # Compute pixel-change partition C (Direct) vs U (Indirect) in exact encoder grid space
        patch_mask = compute_patch_change_mask(
            frame1=sample.frame1,
            frame2=sample.frame2,
            grid=prep_f2.grid_spec,
            pixel_threshold=self.config.pixel_threshold,
        )

        # Save debug alignment overlay (red = C, blue = U)
        debug_overlay_path: Optional[str] = None
        if self.config.save_debug_overlays:
            overlay_file = (
                Path(self.config.debug_masks_dir)
                / f"{self.config.model.family}_{sample.pair_id}.png"
            )
            save_debug_mask_overlay(
                patch_mask=patch_mask,
                output_path=overlay_file,
                pair_id=sample.pair_id,
                title_extra=f"qtype={sample.question_type}",
            )
            debug_overlay_path = str(overlay_file)

        # --- Cache extraction on Frame 1 ---
        prefill_f1 = self.adapter.run_full_prefill(prep_f1, output_attentions=False)

        # --- Pass 1: Full Fresh on Frame 2 (Ground Truth + Attentions) ---
        prefill_f2 = self.adapter.run_full_prefill(prep_f2, output_attentions=True)
        assert prefill_f2.attentions is not None, "Pass 1 must return eager attention weights."

        # Compute layer-0 vision-encoder embedding drift
        layer0_drift = compute_layer0_embedding_drift(
            embeds_frame1=prefill_f1.layer0_vis_embeds,
            embeds_frame2=prefill_f2.layer0_vis_embeds,
            mask_c=patch_mask.mask_c,
            log_per_token=self.config.log_per_token_signals,
        )

        # Compute layer-wise Eq. (1) D^l, I^l, and indirect share BEFORE freeing full attention tensors
        num_layers = len(prefill_f2.kv_list)
        if len(prefill_f2.attentions) != num_layers:
            raise AssertionError(
                f"{sample.pair_id}: attention layers ({len(prefill_f2.attentions)}) != KV layers ({num_layers})"
            )

        layer_metrics: list[dict[str, Any]] = []
        for l_idx in range(num_layers):
            k1, v1 = prefill_f1.kv_list[l_idx]
            k2, v2 = prefill_f2.kv_list[l_idx]
            lm = compute_layer_staleness(
                layer_idx=l_idx,
                k_frame1=k1,
                v_frame1=v1,
                k_frame2=k2,
                v_frame2=v2,
                attn_layer_pass1=prefill_f2.attentions[l_idx],
                vis_indices=prep_f2.vis_indices,
                question_indices=prep_f2.question_indices,
                last_prompt_idx=prep_f2.last_prompt_idx,
                mask_c=patch_mask.mask_c,
                strict_assertions=self.config.strict_assertions,
            )
            layer_metrics.append(lm)

        # Drop full eager attention matrices immediately to keep L4 VRAM low during decoding
        prefill_f2.attentions = None

        # Pass 1 greedy generation (ground truth)
        gen_pass1 = self.adapter.generate_from_full_prefill(
            prefill=prefill_f2,
            prepared=prep_f2,
            max_new_tokens=self.config.max_new_tokens,
        )

        # --- Pass 2: Full Visual KV Reuse (all visual tokens from Frame 1) ---
        mask_none_c = torch.zeros(patch_mask.num_tokens, dtype=torch.bool)
        cache_pass2 = splice_visual_kv_prefix(
            kv_frame1=prefill_f1.kv_list,
            kv_frame2=prefill_f2.kv_list,
            vis_indices=prep_f2.vis_indices,
            refresh_mask_c=mask_none_c,
            prefix_len=prep_f2.vis_end,
            device=self.adapter.device,
            config=self.adapter.model.config,
        )
        gen_pass2 = self.adapter.generate_from_prefix_kv(
            prefix_cache=cache_pass2,
            prepared=prep_f2,
            max_new_tokens=self.config.max_new_tokens,
        )

        # --- Pass 3: Isolation Test (refresh ONLY C with Frame 2 fresh KV; keep U on Frame 1 cached KV) ---
        mask_c_tensor = torch.from_numpy(patch_mask.mask_c)
        cache_pass3 = splice_visual_kv_prefix(
            kv_frame1=prefill_f1.kv_list,
            kv_frame2=prefill_f2.kv_list,
            vis_indices=prep_f2.vis_indices,
            refresh_mask_c=mask_c_tensor,
            prefix_len=prep_f2.vis_end,
            device=self.adapter.device,
            config=self.adapter.model.config,
        )
        gen_pass3 = self.adapter.generate_from_prefix_kv(
            prefix_cache=cache_pass3,
            prepared=prep_f2,
            max_new_tokens=self.config.max_new_tokens,
        )

        cmp_pass2 = compute_answer_comparison(
            pass1_answer=gen_pass1.text,
            pass1_token_ids=gen_pass1.token_ids,
            cmp_answer=gen_pass2.text,
            cmp_token_ids=gen_pass2.token_ids,
        )
        cmp_pass3 = compute_answer_comparison(
            pass1_answer=gen_pass1.text,
            pass1_token_ids=gen_pass1.token_ids,
            cmp_answer=gen_pass3.text,
            cmp_token_ids=gen_pass3.token_ids,
        )

        # Mandatory zero-drift assertions on identical-frame control
        if self.config.strict_assertions and sample.is_identical_control:
            atol = self.config.identical_drift_atol
            if patch_mask.num_direct != 0:
                raise AssertionError(
                    f"Identical-frame control {sample.pair_id} must have C=empty, got |C|={patch_mask.num_direct}"
                )
            if layer0_drift["max_all"] > atol:
                raise AssertionError(
                    f"Identical-frame control {sample.pair_id} layer-0 drift {layer0_drift['max_all']:.6e} > {atol}"
                )
            max_delta_v = max(m["delta_v_max"] for m in layer_metrics)
            if max_delta_v > atol:
                raise AssertionError(
                    f"Identical-frame control {sample.pair_id} max delta_v {max_delta_v:.6e} > {atol}"
                )
            max_d = max(m["D_l"] for m in layer_metrics)
            max_i = max(m["I_l"] for m in layer_metrics)
            if max_d > atol or max_i > atol:
                raise AssertionError(
                    f"Identical-frame control {sample.pair_id} non-zero D^l ({max_d:.3e}) or I^l ({max_i:.3e})"
                )
            if cmp_pass3["answer_flipped"] or cmp_pass3["first_diverged_token_idx"] != -1:
                raise AssertionError(
                    f"Identical-frame control {sample.pair_id} flipped answer: "
                    f"Pass1={gen_pass1.text!r} vs Pass3={gen_pass3.text!r}"
                )

        # Aggregate summary stats across layers (excluding None indirect shares)
        valid_shares = [m["indirect_share"] for m in layer_metrics if m["indirect_share"] is not None]
        mean_indirect_share = float(np.mean(valid_shares)) if valid_shares else None
        mean_D_l = float(np.mean([m["D_l"] for m in layer_metrics]))
        mean_I_l = float(np.mean([m["I_l"] for m in layer_metrics]))

        elapsed_s = round(time.perf_counter() - t0, 3)

        record: dict[str, Any] = {
            "pair_id": sample.pair_id,
            "model_id": self.config.model.model_id,
            "model_family": self.config.model.family,
            "llm_visual_attention_mask": self.adapter.llm_visual_attention_mask,
            "vision_encoder_attention_mask": self.adapter.vision_encoder_attention_mask,
            "dataset": sample.dataset,
            "question": sample.question,
            "question_type": sample.question_type,
            "expected_change_pct": sample.expected_change_pct,
            "is_identical_control": sample.is_identical_control,
            "metadata": sample.metadata,
            "grid": {
                "resized_height": prep_f2.grid_spec.resized_height,
                "resized_width": prep_f2.grid_spec.resized_width,
                "llm_grid_h": prep_f2.grid_spec.llm_grid_h,
                "llm_grid_w": prep_f2.grid_spec.llm_grid_w,
                "cell_h": prep_f2.grid_spec.cell_h,
                "cell_w": prep_f2.grid_spec.cell_w,
            },
            "seq_len": prep_f2.seq_len,
            "vis_start": prep_f2.vis_start,
            "vis_end": prep_f2.vis_end,
            "question_token_count": len(prep_f2.question_indices),
            "num_vis_tokens": patch_mask.num_tokens,
            "num_direct_C": patch_mask.num_direct,
            "num_indirect_U": patch_mask.num_indirect,
            "changed_token_fraction": patch_mask.changed_token_fraction,
            "changed_pixel_fraction": patch_mask.changed_pixel_fraction,
            "pixel_threshold": patch_mask.pixel_threshold,
            "pixel_threshold_rule": patch_mask.threshold_rule,
            "pixel_scale": "RGB_0_255",
            "debug_overlay_path": debug_overlay_path,
            # Layer-0 vision encoder drift
            "layer0_drift": layer0_drift,
            # Layer-wise LLM Eq. (1) metrics
            "num_layers": num_layers,
            "mean_D_l": mean_D_l,
            "mean_I_l": mean_I_l,
            "mean_indirect_share": mean_indirect_share,
            "layers": layer_metrics,
            # Answers & divergence (Pass 1 vs Pass 2 vs Pass 3)
            "pass1_answer": gen_pass1.text,
            "pass2_answer": gen_pass2.text,
            "pass3_answer": gen_pass3.text,
            "pass1_token_ids": gen_pass1.token_ids,
            "pass2_token_ids": gen_pass2.token_ids,
            "pass3_token_ids": gen_pass3.token_ids,
            "pass2_flipped": cmp_pass2["answer_flipped"],
            "pass2_first_diverged_token_idx": cmp_pass2["first_diverged_token_idx"],
            "answer_flipped": cmp_pass3["answer_flipped"],
            "first_diverged_token_idx": cmp_pass3["first_diverged_token_idx"],
            "elapsed_seconds": elapsed_s,
        }

        if self.config.log_per_token_signals:
            record["mask_C_indices"] = np.flatnonzero(patch_mask.mask_c).tolist()
            record["patch_mean_l1"] = [round(float(x), 4) for x in patch_mask.patch_mean_l1.tolist()]
            record["patch_max_l1"] = [round(float(x), 4) for x in patch_mask.patch_max_l1.tolist()]

        # Explicit cleanup for Colab L4 VRAM stability
        del prefill_f1, prefill_f2, cache_pass2, cache_pass3
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return record

    def run(self, samples: Iterable[FramePairSample], resume: bool = True) -> list[dict[str, Any]]:
        """Run all samples with per-pair JSONL checkpointing and optional Parquet export."""
        completed_ids = load_completed_pair_ids(self.jsonl_path) if resume else set()
        if not resume and self.jsonl_path.exists():
            self.jsonl_path.unlink()

        records: list[dict[str, Any]] = []
        for sample in samples:
            if sample.pair_id in completed_ids:
                print(f"[SKIP] {sample.pair_id} already completed in {self.jsonl_path}")
                continue
            print(f"[RUN]  {sample.pair_id} ({sample.question_type}, target_change={sample.expected_change_pct}%)")
            rec = self.evaluate_pair(sample)
            append_jsonl_atomic(self.jsonl_path, rec)
            records.append(rec)
            share_str = f"{rec['mean_indirect_share']:.3f}" if rec["mean_indirect_share"] is not None else "N/A"
            print(
                f"       |C|={rec['num_direct_C']}/{rec['num_vis_tokens']} "
                f"({100.0 * rec['changed_token_fraction']:.1f}%), "
                f"mean_D={rec['mean_D_l']:.4f}, mean_I={rec['mean_I_l']:.4f}, "
                f"ind_share={share_str}, "
                f"P2_flip={rec['pass2_flipped']}, P3_flip={rec['answer_flipped']} "
                f"({rec['elapsed_seconds']}s)"
            )

        if self.config.write_parquet and self.jsonl_path.exists():
            export_jsonl_to_parquet(self.jsonl_path, self.parquet_path)

        return records
