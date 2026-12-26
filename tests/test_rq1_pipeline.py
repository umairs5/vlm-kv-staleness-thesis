"""Unit and real-HF-architecture integration tests for the RQ1 pipeline.

Runs cleanly on CPU in seconds by instantiating tiny 2-layer real
`Qwen2_5_VLForConditionalGeneration` and `SmolVLMForConditionalGeneration` models
(no multi-GB checkpoint download required).
"""

from __future__ import annotations

import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

# Import pyarrow before torch on Windows to avoid a pyarrow/torch DLL load-order conflict.
try:
    import pyarrow  # noqa: F401
except Exception:
    pass

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import torch
from transformers import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    SmolVLMConfig,
    SmolVLMForConditionalGeneration,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import MODEL_PRESETS, ModelSpec, RQ1Config
from src.kv_cache import splice_visual_kv_prefix
from src.masks import (
    build_qwen25_grid_spec,
    build_smolvlm2_grid_spec,
    compute_patch_change_mask,
    save_debug_mask_overlay,
)
from src.metrics import (
    assert_causal_attention_valid,
    compute_answer_comparison,
    compute_layer0_embedding_drift,
    compute_layer_staleness,
    first_diverged_token_idx,
    normalize_answer,
)
from src.models.qwen25_vl import Qwen25VLAdapter
from src.models.smolvlm2 import SmolVLM2Adapter
from src.diagnostics import run_all_checks
from src.plotting import generate_all_rq1_plots
from src.runner import RQ1Runner, load_completed_pair_ids
from src.synthetic import build_synthetic_smoke_pairs


# ---------------------------------------------------------------------------
# 1. Pure unit tests: normalization, divergence, masks, and Eq. (1) math
# ---------------------------------------------------------------------------


def test_answer_normalization_and_divergence():
    assert normalize_answer("  Red   Circle!! ") == "red circle"
    assert normalize_answer("Yes.") == "yes"
    assert normalize_answer("Left half,") == "left half"

    assert first_diverged_token_idx([10, 20, 30], [10, 20, 30]) == -1
    assert first_diverged_token_idx([10, 20, 30], [10, 99, 30]) == 1
    assert first_diverged_token_idx([10, 20], [10, 20, 30]) == 2
    assert first_diverged_token_idx([], []) == -1

    cmp_same = compute_answer_comparison("Red circle.", [1, 2], "  red   circle! ", [1, 2])
    assert cmp_same["answer_flipped"] is False
    assert cmp_same["first_diverged_token_idx"] == -1

    cmp_diff = compute_answer_comparison("Red circle.", [1, 2], "Green square.", [3, 4])
    assert cmp_diff["answer_flipped"] is True
    assert cmp_diff["first_diverged_token_idx"] == 0


def test_synthetic_masks_qwen_and_smolvlm(tmp_path: Path):
    samples = build_synthetic_smoke_pairs()
    assert len(samples) == 5

    qwen_grid = build_qwen25_grid_spec((1, 32, 32), patch_size=14, merge_size=2)
    assert qwen_grid.num_tokens == 256

    # Control pair: C must be empty
    pm0 = compute_patch_change_mask(samples[0].frame1, samples[0].frame2, qwen_grid, pixel_threshold=0.0)
    assert pm0.num_direct == 0
    assert pm0.num_indirect == 256
    assert float(pm0.patch_max_l1.max()) == 0.0
    assert float(pm0.patch_mean_l1.max()) == 0.0

    # Exact synthetic areas on Qwen2.5-VL 16x16 grid: 12, 12, 49, 104
    expected_c = [0, 12, 12, 49, 104]
    for s, exp_c in zip(samples, expected_c):
        pm = compute_patch_change_mask(s.frame1, s.frame2, qwen_grid, pixel_threshold=0.0)
        assert pm.num_direct == exp_c, f"{s.pair_id}: expected {exp_c}, got {pm.num_direct}"
        out = save_debug_mask_overlay(pm, tmp_path / f"qwen_{s.pair_id}.png", pair_id=s.pair_id)
        assert out.exists() and out.stat().st_size > 1000

    # Configurable real-video threshold (>0) should mark fewer or equal patches than threshold=0
    pm_real = compute_patch_change_mask(samples[1].frame1, samples[1].frame2, qwen_grid, pixel_threshold=20.0)
    assert pm_real.num_direct <= 12

    # SmolVLM2 384x384 -> 9x9 = 81 tokens
    smol_grid = build_smolvlm2_grid_spec(image_size=384, patch_size=14, scale_factor=3)
    assert smol_grid.num_tokens == 81
    pm0_smol = compute_patch_change_mask(samples[0].frame1, samples[0].frame2, smol_grid, pixel_threshold=0.0)
    assert pm0_smol.num_direct == 0
    pm4_smol = compute_patch_change_mask(samples[4].frame1, samples[4].frame2, smol_grid, pixel_threshold=0.0)
    assert pm4_smol.num_direct > 20


def test_gqa_eq1_staleness_exact_math():
    """Verify exact head-mapped GQA calculation of D^l, I^l, and indirect_share."""
    # Sequence length S=6: [prefix=0, vis=1,2,3, q=4, last=5]
    # H_q=4, H_kv=2 (group_size=2), D_head=2
    h_q, h_kv, s_len, d_head = 4, 2, 6, 2
    vis_indices = torch.tensor([1, 2, 3], dtype=torch.long)
    mask_c = np.array([True, False, False], dtype=bool)  # token 0 in C, tokens 1,2 in U

    v1 = torch.zeros(1, h_kv, s_len, d_head)
    v2 = torch.zeros(1, h_kv, s_len, d_head)
    # KV head 0 (serves Q heads 0,1): drift [3.0, 1.0, 0.0] on vis tokens
    v2[0, 0, 1, 0] = 3.0
    v2[0, 0, 2, 0] = 1.0
    # KV head 1 (serves Q heads 2,3): drift [0.0, 2.0, 4.0] on vis tokens
    v2[0, 1, 2, 0] = 2.0
    v2[0, 1, 3, 0] = 4.0

    # Valid causal attention matrix [1, H_q, S, S]
    attn = torch.zeros(1, h_q, s_len, s_len)
    for q in range(s_len):
        attn[0, :, q, : q + 1] = 1.0 / (q + 1)
    # Override row q=4 explicitly so we can compute hand-verified D^l and I^l:
    # All 4 query heads put weights [0.2, 0.3, 0.1] on vis tokens [1, 2, 3], rest 0.4 on pos 0
    attn[0, :, 4, :] = 0.0
    attn[0, :, 4, 0] = 0.4
    attn[0, :, 4, 1] = 0.2  # C
    attn[0, :, 4, 2] = 0.3  # U
    attn[0, :, 4, 3] = 0.1  # U

    res = compute_layer_staleness(
        layer_idx=0,
        k_frame1=v1,
        v_frame1=v1,
        k_frame2=v2,
        v_frame2=v2,
        attn_layer_pass1=attn,
        vis_indices=vis_indices,
        question_indices=[4],
        last_prompt_idx=5,
        mask_c=mask_c,
        strict_assertions=True,
    )

    # Hand-calculated exact GQA values:
    # Q heads 0,1 (KV head 0): C = 0.2*3 = 0.6;  U = 0.3*1 + 0.1*0 = 0.3
    # Q heads 2,3 (KV head 1): C = 0.2*0 = 0.0;  U = 0.3*2 + 0.1*4 = 1.0
    # Head average: D_l = (0.6 + 0.6 + 0 + 0) / 4 = 0.30
    #               I_l = (0.3 + 0.3 + 1.0 + 1.0) / 4 = 0.65
    assert np.isclose(res["D_l"], 0.30, atol=1e-6)
    assert np.isclose(res["I_l"], 0.65, atol=1e-6)
    assert np.isclose(res["indirect_share"], 0.65 / 0.95, atol=1e-6)
    assert np.isclose(res["attn_sum_C"], 0.2, atol=1e-6)
    assert np.isclose(res["attn_sum_U"], 0.4, atol=1e-6)

    # Ensure causal assertion rejects leaked future attention
    bad_attn = attn.clone()
    bad_attn[0, 0, 4, 5] = 0.1
    bad_attn[0, 0, 4, 0] = 0.3
    raised = False
    try:
        assert_causal_attention_valid(bad_attn, [4])
    except AssertionError:
        raised = True
    assert raised, "Expected AssertionError for non-causal future attention weight."


def test_layer0_embedding_drift():
    e1 = torch.zeros(4, 8)
    e2 = torch.zeros(4, 8)
    e2[0, 0] = 3.0  # C
    e2[1, 0] = 4.0  # C
    e2[2, 0] = 1.0  # U
    mask_c = np.array([True, True, False, False])
    res = compute_layer0_embedding_drift(e1, e2, mask_c, log_per_token=True)
    assert np.isclose(res["sum_C"], 7.0)
    assert np.isclose(res["sum_U"], 1.0)
    assert np.isclose(res["mean_C"], 3.5)
    assert np.isclose(res["mean_U"], 0.5)
    assert np.isclose(res["indirect_share_unweighted"], 1.0 / 8.0)
    assert len(res["per_token_l2"]) == 4


# ---------------------------------------------------------------------------
# 2. Tiny dummy tokenizer & processors for REAL HF Qwen2.5-VL & SmolVLM2 models
# ---------------------------------------------------------------------------


class _TinyTokenizer:
    def __init__(self, image_token_id: int, eos_token_id: int = 2, vocab_size: int = 256):
        self.image_token_id = image_token_id
        self.eos_token_id = eos_token_id
        self.all_special_ids = [0, 1, 2, image_token_id, 4, 5]
        self.vocab_size = vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Deterministic word-hash encoding into [10, vocab_size - 1]
        words = text.strip().split()
        return [10 + (sum(ord(ch) for ch in w) % (self.vocab_size - 15)) for w in words] or [10]

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        toks = [int(t) for t in token_ids if not (skip_special_tokens and int(t) in self.all_special_ids)]
        return " ".join(f"tok{t}" for t in toks)


class _TinyQwen25Processor:
    def __init__(self, image_token_id: int, patch_size: int = 14, merge_size: int = 2):
        self.tokenizer = _TinyTokenizer(image_token_id=image_token_id)
        self.patch_size = patch_size
        self.merge_size = merge_size

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        for item in messages[0]["content"]:
            if item["type"] == "text":
                return item["text"]
        return "describe"

    def __call__(self, text, images, padding=False, return_tensors="pt"):
        img = images[0].convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]
        h, w, c = arr.shape
        p = self.patch_size
        m = self.merge_size
        gh, gw = h // p, w // p
        # Qwen2.5-VL exact patch layout (temporal_patch_size = 2)
        frames = np.stack([arr, arr], axis=0).transpose(0, 3, 1, 2)  # [2, 3, H, W]
        patches = frames.reshape(1, 2, c, gh // m, m, p, gw // m, m, p)
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flat = patches.reshape(gh * gw, c * 2 * p * p)

        n_vis = (gh // m) * (gw // m)
        q_ids = self.tokenizer.encode(text[0])
        # [BOS, vision_start, <image_pad>*n_vis, vision_end, ...question..., assistant_hdr]
        seq = [1, 4] + [self.tokenizer.image_token_id] * n_vis + [5] + q_ids + [6]
        return {
            "input_ids": torch.tensor([seq], dtype=torch.long),
            "attention_mask": torch.ones((1, len(seq)), dtype=torch.long),
            "pixel_values": torch.from_numpy(flat).float(),
            "image_grid_thw": torch.tensor([[1, gh, gw]], dtype=torch.long),
        }


class _TinySmolVLMProcessor:
    def __init__(self, image_token_id: int, image_size: int = 84, patch_size: int = 14, scale_factor: int = 3):
        self.tokenizer = _TinyTokenizer(image_token_id=image_token_id)
        self.image_size = image_size
        self.patch_size = patch_size
        self.scale_factor = scale_factor

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        for item in messages[0]["content"]:
            if item["type"] == "text":
                return item["text"]
        return "describe"

    def __call__(self, text, images, return_tensors="pt"):
        img = images[0].convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]
        pv = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).unsqueeze(0)  # [1, 1, 3, H, W]
        pam = torch.ones((1, 1, self.image_size, self.image_size), dtype=torch.bool)
        grid_side = self.image_size // self.patch_size
        n_vis = (grid_side // self.scale_factor) ** 2
        q_ids = self.tokenizer.encode(text)
        seq = [1, 4] + [self.tokenizer.image_token_id] * n_vis + [5] + q_ids + [6]
        return {
            "input_ids": torch.tensor([seq], dtype=torch.long),
            "attention_mask": torch.ones((1, len(seq)), dtype=torch.long),
            "pixel_values": pv,
            "pixel_attention_mask": pam,
        }


# ---------------------------------------------------------------------------
# 3. End-to-end tests with REAL Hugging Face Qwen2.5-VL & SmolVLM2 model classes
# ---------------------------------------------------------------------------


def test_real_hf_qwen25_vl_end_to_end_pipeline(tmp_path: Path):
    """Run the full 3-pass RQ1 pipeline on a real tiny Qwen2_5_VLForConditionalGeneration."""
    torch.manual_seed(42)
    image_token_id = 3
    cfg = Qwen2_5_VLConfig(
        image_token_id=image_token_id,
        video_token_id=7,
        vision_start_token_id=4,
        vision_end_token_id=5,
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": 32,
            "window_size": 56,
            "fullatt_block_indexes": [1],
            "in_channels": 3,
        },
        text_config={
            "vocab_size": 256,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,  # Real GQA!
            "head_dim": 8,
            "max_position_embeddings": 1024,
            "rope_scaling": {"type": "default", "mrope_section": [2, 1, 1]},
            "bos_token_id": 1,
            "eos_token_id": 2,
            "use_cache": True,
        },
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"

    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    # 112x112 => 8x8 raw patches => 4x4 = 16 merged LLM visual tokens
    spec = ModelSpec(
        family="qwen25_vl",
        model_id="tiny/qwen25_vl_test",
        dtype="float32",
        attn_implementation="eager",
        fixed_width=112,
        fixed_height=112,
    )
    proc = _TinyQwen25Processor(image_token_id=image_token_id, patch_size=14, merge_size=2)
    adapter = Qwen25VLAdapter(spec=spec, model=model, processor=proc, device=torch.device("cpu"))

    samples = build_synthetic_smoke_pairs()

    # Verify causal prefix-splice equivalence: Pass 1 fresh == generate_from_prefix_kv(all fresh C)
    prep = adapter.prepare_prompt(samples[1].frame2, samples[1].question)
    pf = adapter.run_full_prefill(prep, output_attentions=True)
    gen_direct = adapter.generate_from_full_prefill(pf, prep, max_new_tokens=6)
    all_c = torch.ones(prep.vis_indices.numel(), dtype=torch.bool)
    fresh_prefix_cache = splice_visual_kv_prefix(
        kv_frame1=pf.kv_list,
        kv_frame2=pf.kv_list,
        vis_indices=prep.vis_indices,
        refresh_mask_c=all_c,
        prefix_len=prep.vis_end,
        device=adapter.device,
        config=model.config,
    )
    gen_spliced = adapter.generate_from_prefix_kv(fresh_prefix_cache, prep, max_new_tokens=6)
    assert torch.allclose(gen_direct.first_token_logits, gen_spliced.first_token_logits, atol=1e-4)
    assert gen_direct.token_ids == gen_spliced.token_ids

    # Run all 5 smoke-test pairs through RQ1Runner
    rq1_cfg = RQ1Config(
        model=spec,
        output_dir=tmp_path / "results",
        debug_masks_dir=tmp_path / "debug_masks",
        run_name="tiny_qwen25_smoke",
        pixel_threshold=0.0,
        max_new_tokens=6,
        save_debug_overlays=True,
        write_parquet=True,
        strict_assertions=True,
        identical_drift_atol=1e-5,
    )
    runner = RQ1Runner(adapter=adapter, config=rq1_cfg)
    records = runner.run(samples, resume=False)
    assert len(records) == 5
    assert runner.jsonl_path.exists()
    assert runner.parquet_path.exists()

    # Verify identical control (pair 0) has zero drift and no flip
    ctrl = records[0]
    assert ctrl["is_identical_control"] is True
    assert ctrl["num_direct_C"] == 0
    assert ctrl["mean_D_l"] == 0.0
    assert ctrl["mean_I_l"] == 0.0
    assert ctrl["mean_indirect_share"] is None
    assert ctrl["answer_flipped"] is False
    assert ctrl["first_diverged_token_idx"] == -1

    # Verify edited pairs produce positive direct & indirect staleness
    for rec in records[1:]:
        assert rec["num_direct_C"] > 0
        assert rec["num_indirect_U"] > 0
        assert rec["mean_D_l"] > 0.0
        assert rec["mean_I_l"] > 0.0
        assert 0.0 <= rec["mean_indirect_share"] <= 1.0
        assert len(rec["patch_mean_l1"]) == 16
        assert len(rec["patch_max_l1"]) == 16
        assert len(rec["layer0_drift"]["per_token_l2"]) == 16

    # Verify resume skips all 5 already-completed pairs
    assert len(load_completed_pair_ids(runner.jsonl_path)) == 5
    resumed = runner.run(samples, resume=True)
    assert len(resumed) == 0

    # Verify all 3 plots + diagnostic Checks 1-3 generate cleanly from the real JSONL output
    plot_paths = generate_all_rq1_plots([runner.jsonl_path], output_dir=tmp_path / "plots")
    assert len(plot_paths) == 3
    for p in plot_paths.values():
        assert p.exists() and p.stat().st_size > 1000

    diag = run_all_checks(
        runner.jsonl_path,
        plot_output_path=tmp_path / "plots" / "fig_d_per_token_and_layer0_vs_llm.png",
        verbose=False,
    )
    assert len(diag["check1_control"]) == 1
    assert diag["check1_control"].iloc[0]["|C|"] == 0
    assert diag["check1_control"].iloc[0]["max_D_l"] == 0.0
    assert diag["check1_control"].iloc[0]["max_I_l"] == 0.0
    assert len(diag["check2_per_token"]) == 5
    assert len(diag["check3_layer0_vs_llm"]) == 4
    assert diag["plot_path"].exists() and diag["plot_path"].stat().st_size > 1000


def test_real_hf_smolvlm2_end_to_end_pipeline(tmp_path: Path):
    """Run the 3-pass RQ1 pipeline on a real tiny SmolVLMForConditionalGeneration."""
    torch.manual_seed(7)
    image_token_id = 3
    # 84x84, patch_size=14 => 6x6 raw patches; scale_factor=3 => 2x2 = 4 visual tokens
    cfg = SmolVLMConfig(
        image_token_id=image_token_id,
        scale_factor=3,
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "image_size": 84,
            "patch_size": 14,
            "num_channels": 3,
        },
        text_config={
            "model_type": "llama",
            "vocab_size": 256,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,  # Real GQA!
            "max_position_embeddings": 512,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "use_cache": True,
        },
    )
    cfg._attn_implementation = "eager"
    cfg.text_config._attn_implementation = "eager"

    model = SmolVLMForConditionalGeneration(cfg).eval()
    spec = ModelSpec(
        family="smolvlm2",
        model_id="tiny/smolvlm2_test",
        dtype="float32",
        attn_implementation="eager",
        fixed_width=84,
        fixed_height=84,
        smolvlm_do_image_splitting=False,
        smolvlm_image_size=84,
    )
    proc = _TinySmolVLMProcessor(image_token_id=image_token_id, image_size=84, patch_size=14, scale_factor=3)
    adapter = SmolVLM2Adapter(spec=spec, model=model, processor=proc, device=torch.device("cpu"))

    samples = build_synthetic_smoke_pairs()[:2]  # control + 5% edit
    rq1_cfg = RQ1Config(
        model=spec,
        output_dir=tmp_path / "results_smol",
        debug_masks_dir=tmp_path / "debug_masks_smol",
        run_name="tiny_smolvlm2_smoke",
        pixel_threshold=0.0,
        max_new_tokens=5,
        save_debug_overlays=True,
        write_parquet=True,
        strict_assertions=True,
        identical_drift_atol=1e-5,
    )
    runner = RQ1Runner(adapter=adapter, config=rq1_cfg)
    records = runner.run(samples, resume=False)
    assert len(records) == 2
    assert records[0]["num_direct_C"] == 0
    assert records[0]["mean_D_l"] == 0.0 and records[0]["mean_I_l"] == 0.0
    assert records[1]["num_direct_C"] > 0
    assert records[1]["mean_D_l"] > 0.0
    assert records[1]["mean_I_l"] > 0.0


if __name__ == "__main__":
    import traceback

    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        tests = [
            ("test_answer_normalization_and_divergence", lambda: test_answer_normalization_and_divergence()),
            ("test_synthetic_masks_qwen_and_smolvlm", lambda: test_synthetic_masks_qwen_and_smolvlm(tmp_root / "t1")),
            ("test_gqa_eq1_staleness_exact_math", lambda: test_gqa_eq1_staleness_exact_math()),
            ("test_layer0_embedding_drift", lambda: test_layer0_embedding_drift()),
            ("test_real_hf_qwen25_vl_end_to_end_pipeline", lambda: test_real_hf_qwen25_vl_end_to_end_pipeline(tmp_root / "t2")),
            ("test_real_hf_smolvlm2_end_to_end_pipeline", lambda: test_real_hf_smolvlm2_end_to_end_pipeline(tmp_root / "t3")),
        ]
        failed = 0
        for name, fn in tests:
            try:
                fn()
                print(f"[PASS] {name}", flush=True)
            except BaseException as exc:
                failed += 1
                print(f"[FAIL] {name}: {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc(file=sys.stdout)
                sys.stdout.flush()
        if failed:
            raise SystemExit(1)
        print(f"\nAll {len(tests)} tests passed!", flush=True)
