# RQ1: Direct vs. Indirect Visual KV Staleness in Edge VLMs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/umairs5/vlm-kv-staleness-thesis/blob/main/notebooks/rq1_colab_l4.ipynb)

Modular PyTorch / Hugging Face implementation of **RQ1 (Decomposition)** from *Where Does Visual KV Staleness Come From? Direct and Indirect Staleness under Frame Reuse in Edge Vision-Language Models*, designed for **Google Colab T4 (16 GB, auto-FP16) / L4 (24 GB, BF16)** with atomic per-pair resumable checkpointing.

## Definitions Implemented

1. **Direct ($C$) vs. Indirect ($U$) partition (`src/masks.py`):**
   - Computed in exact encoder input pixel coordinates on the **RGB `[0, 255]` float32** scale.
   - **Synthetic lossless edits (`pixel_threshold == 0.0`):** token $i \in C$ iff `patch_max_l1[i] > 0.0`.
   - **Real / compressed video (`pixel_threshold > 0.0`):** token $i \in C$ iff `patch_mean_l1[i] > pixel_threshold`.
   - Raw per-token `patch_mean_l1` and `patch_max_l1` are logged to JSONL for offline threshold sweeps.
2. **Vision-encoder layer-0 drift (`src/metrics.py`):**
   - Post-projector representation drift $\|e_i^{(t)} - e_i^{(t-1)}\|_2$ logged per token and aggregated over $C$ and $U$.
3. **LLM layer-wise GQA-aware Eq. (1) decomposition (`src/metrics.py`):**
   - For query head $h \in \{1..H_q\}$ mapped to KV head $g(h) = \lfloor h / (H_q / H_{kv}) \rfloor$:
     $$c_i^l = \frac{1}{H_q}\sum_{h=1}^{H_q} a_{i,h}^l \|v_{i,g(h)}^{(t)} - v_{i,g(h)}^{(t-1)}\|_2, \qquad D^l = \sum_{i \in C} c_i^l, \qquad I^l = \sum_{i \in U} c_i^l, \qquad \text{Indirect Share} = \frac{I^l}{D^l + I^l}$$
   - Logged for both **question-token mean attention** (primary) and **last prompt token attention** (secondary).
4. **3-Pass Protocol & Answer Divergence (`src/runner.py`):**
   - **Pass 1 (Full Fresh):** Full prefill + greedy decoding on `Frame_2` (ground truth).
   - **Pass 2 (Full Visual Reuse):** Reuse all visual KV entries from `Frame_1` on `Frame_2`'s query.
   - **Pass 3 (Isolation Test):** Refresh **only** $C$ with fresh `Frame_2` K/V while keeping $U$ on `Frame_1`'s cached K/V.
   - `answer_flipped`: normalized exact-string inequality (lowercase, strip whitespace, collapse spaces, strip trailing punctuation) vs. Pass 1, alongside `first_diverged_token_idx` (`-1` if identical).

## Repository Layout

- `src/config.py` — `ModelSpec`, `RQ1Config`, and presets (`qwen25_vl_3b`, `smolvlm2_2.2b`).
- `src/kv_cache.py` — Version-resilient `DynamicCache` read/clone/splice helpers (`transformers 4.49–4.57+`).
- `src/masks.py` — Exact token-grid geometry for Qwen2.5-VL (`min_pixels == max_pixels`, `28x28` merged cells) and SmolVLM2 (`do_image_splitting=False`, `42x42` cells on `384x384`), plus `debug_masks/` overlay rendering.
- `src/metrics.py` — Eq. (1) GQA decomposition, layer-0 drift, causal attention assertions, and answer flip metrics.
- `src/models/` — `BaseVLMAdapter`, `Qwen25VLAdapter` (3D M-RoPE), and `SmolVLM2Adapter` (1D RoPE).
- `src/synthetic.py` — Deterministic 5-pair synthetic smoke test (0% identical control, ~5% on-target, ~5% off-target, ~20% spatial, ~40% spatial).
- `src/runner.py` — 3-pass orchestrator with atomic JSONL + Parquet checkpointing and resume.
- `src/plotting.py` — Generates `(a)` $D^l$ vs. $I^l$ across layers, `(b)` indirect share by change size & question type, and `(c)` Pass 2 vs. Pass 3 answer flip rate.
- `scripts/run_smoke_test.py`, `scripts/plot_rq1.py` — CLI entrypoints.
- `notebooks/rq1_colab_l4.ipynb` — Turnkey Colab L4 notebook.
- `tests/test_rq1_pipeline.py` — Unit + real Hugging Face tiny-model integration tests.

## Version Constraints (Colab L4)

- `transformers>=4.49.0,<5.0.0` (both `qwen2_5_vl` and `smolvlm` require `>=4.49.0`; tested against `4.57.1`).
- `torch>=2.3.0`, `accelerate>=0.34.0`, `num2words>=0.5.13` (for SmolVLM2), `qwen-vl-utils>=0.0.10`.
- Tip: set `USE_TF=0` / `TRANSFORMERS_NO_TF=1` on machines with TensorFlow installed to avoid slow `transformers` import overhead.

## Quick Commands

```bash
# Run unit + real HF tiny-model integration tests (CPU, ~10s)
pytest tests/test_rq1_pipeline.py -v

# Generate synthetic pairs + visual alignment overlays without loading 6GB weights
python scripts/run_smoke_test.py --model qwen25_vl_3b --masks-only
python scripts/run_smoke_test.py --model smolvlm2_2.2b --masks-only

# Run full 5-pair smoke test on Colab L4 GPU
python scripts/run_smoke_test.py --model qwen25_vl_3b
python scripts/run_smoke_test.py --model smolvlm2_2.2b

# Regenerate plots from any JSONL log
python scripts/plot_rq1.py --jsonl results/rq1_smoke_qwen25_vl_3b.jsonl --out results/plots
```
