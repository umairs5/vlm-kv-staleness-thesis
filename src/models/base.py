"""Abstract base VLM adapter and shared suffix-prefill + greedy decoding engine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from PIL import Image
import torch
from transformers.cache_utils import DynamicCache

from ..config import ModelSpec
from ..kv_cache import build_dynamic_cache, extract_kv_list
from ..masks import TokenGridSpec


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    """Resolve torch dtype with automatic T4 (SM < 8.0) fallback from bfloat16 -> float16."""
    name = dtype_name.lower()
    if name == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    if name == "bfloat16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            gpu_name = torch.cuda.get_device_name(device)
            print(
                f"[DTYPE] {gpu_name} does not support native bfloat16 Tensor Cores; "
                "falling back to torch.float16 for fast inference (metrics remain float32)."
            )
            return torch.float16
        return torch.bfloat16
    if name == "float16":
        return torch.float16 if device.type == "cuda" else torch.float32
    if name == "float32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def resolve_device(device: Optional[str] = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class PreparedPrompt:
    """Tokenized single-frame prompt with exact visual/question spans and RoPE positions."""

    inputs: dict[str, Any]
    grid_spec: TokenGridSpec
    vis_indices: torch.Tensor  # 1D LongTensor of visual token positions [N_vis]
    vis_start: int
    vis_end: int
    question_indices: list[int]  # Prompt indices corresponding to user question tokens
    last_prompt_idx: int
    seq_len: int
    full_position_ids: torch.Tensor  # [3, 1, S] for Qwen2.5-VL or [1, S] for SmolVLM2
    rope_deltas: Optional[torch.Tensor] = None


@dataclass
class PrefillResult:
    """Outputs captured from a full prefill pass."""

    kv_list: list[tuple[torch.Tensor, torch.Tensor]]  # Per-layer (K, V) [1, H_kv, S, D_head]
    layer0_vis_embeds: torch.Tensor  # [N_vis, D_llm] post-projector visual embeddings
    first_token_logits: torch.Tensor  # [1, vocab_size]
    attentions: Optional[tuple[torch.Tensor, ...]] = None  # Per-layer [1, H_q, S, S] if requested


@dataclass
class GenerationResult:
    """Greedy-decoded text and token IDs."""

    text: str
    token_ids: list[int]
    first_token_logits: torch.Tensor  # [1, vocab_size]


class BaseVLMAdapter(ABC):
    """Unified interface for frozen VLMs in RQ1 (supports both real HF checkpoints and tiny test models)."""

    llm_visual_attention_mask: str = "causal"
    vision_encoder_attention_mask: str = "bidirectional"

    def __init__(self, spec: ModelSpec, model: torch.nn.Module, processor: Any, device: torch.device):
        self.spec = spec
        self.model = model
        self.processor = processor
        self.device = device
        self.model.eval()

    @property
    def tokenizer(self):
        return self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor

    @property
    def eos_token_ids(self) -> set[int]:
        ids: set[int] = set()
        for src in (getattr(self.model, "generation_config", None), getattr(self.model, "config", None), self.tokenizer):
            val = getattr(src, "eos_token_id", None)
            if isinstance(val, int):
                ids.add(val)
            elif isinstance(val, (list, tuple, set)):
                ids.update(int(x) for x in val if x is not None)
        return ids

    @property
    def num_layers(self) -> int:
        text_cfg = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        return int(text_cfg.num_hidden_layers)

    @property
    def num_query_heads(self) -> int:
        text_cfg = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        return int(text_cfg.num_attention_heads)

    @property
    def num_kv_heads(self) -> int:
        text_cfg = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        return int(getattr(text_cfg, "num_key_value_heads", text_cfg.num_attention_heads))

    @abstractmethod
    def prepare_prompt(self, image: Image.Image, question: str) -> PreparedPrompt:
        """Prepare model inputs with fixed aligned grid, visual token indices, and position_ids."""

    @abstractmethod
    def _vision_projector_module(self) -> torch.nn.Module:
        """Return the module whose forward output is the post-projector layer-0 visual embeddings."""

    @abstractmethod
    def _reshape_vision_hook_output(self, output: Any, expected_n_vis: int) -> torch.Tensor:
        """Normalize hooked layer-0 visual embedding output into shape [N_vis, D_llm]."""

    def _find_question_indices(
        self,
        input_ids: torch.Tensor,
        vis_end: int,
        question: str,
    ) -> list[int]:
        """Locate the user question token indices inside suffix [vis_end, seq_len)."""
        seq_len = int(input_ids.shape[1])
        suffix_ids = input_ids[0, vis_end:].tolist()
        if not suffix_ids:
            return [seq_len - 1]

        # Try exact subsequence match of the tokenized question text inside the suffix
        q_tokens = self.tokenizer.encode(question, add_special_tokens=False)
        if q_tokens:
            m = len(q_tokens)
            for start in range(0, len(suffix_ids) - m + 1):
                if suffix_ids[start : start + m] == q_tokens:
                    return list(range(vis_end + start, vis_end + start + m))

            # Fallback: BPE may merge a leading space/newline into the first token; match q_tokens[1:]
            if m >= 2:
                sub = q_tokens[1:]
                sm = len(sub)
                for start in range(0, len(suffix_ids) - sm + 1):
                    if suffix_ids[start : start + sm] == sub:
                        first_idx = max(0, start - 1)
                        return list(range(vis_end + first_idx, vis_end + start + sm))

        # Final fallback: exclude special tokens in suffix, or use entire suffix
        special_ids = set(getattr(self.tokenizer, "all_special_ids", []) or [])
        non_special = [vis_end + i for i, tid in enumerate(suffix_ids) if tid not in special_ids]
        return non_special if non_special else list(range(vis_end, seq_len))

    @torch.inference_mode()
    def run_full_prefill(
        self,
        prepared: PreparedPrompt,
        output_attentions: bool = False,
    ) -> PrefillResult:
        """Run full fresh prefill and capture KV cache, layer-0 visual embeds, logits, and optional attentions."""
        captured: dict[str, torch.Tensor] = {}

        def _hook(_module, _inp, out):
            captured["embeds"] = self._reshape_vision_hook_output(out, prepared.vis_indices.numel()).detach().clone()

        handle = self._vision_projector_module().register_forward_hook(_hook)
        try:
            call_kwargs = dict(prepared.inputs)
            call_kwargs["use_cache"] = True
            call_kwargs["output_attentions"] = output_attentions
            call_kwargs["output_hidden_states"] = False
            call_kwargs["return_dict"] = True
            # Keep only last token logits to save memory during prefill
            call_kwargs["logits_to_keep"] = 1
            out = self.model(**call_kwargs)
        finally:
            handle.remove()

        if "embeds" not in captured:
            raise RuntimeError("Layer-0 vision projector hook did not fire during full prefill.")

        kv_list = extract_kv_list(out.past_key_values, clone=True, to_cpu=False)
        first_logits = out.logits[:, -1, :].detach().clone()
        attentions = out.attentions if output_attentions else None

        return PrefillResult(
            kv_list=kv_list,
            layer0_vis_embeds=captured["embeds"],
            first_token_logits=first_logits,
            attentions=attentions,
        )

    @torch.inference_mode()
    def greedy_decode_from_cache(
        self,
        past_key_values: DynamicCache,
        first_token_logits: torch.Tensor,
        prepared: PreparedPrompt,
        max_new_tokens: int = 32,
    ) -> GenerationResult:
        """Deterministic greedy decoding (`do_sample=False`) starting from an already-prefilled KV cache."""
        eos_ids = self.eos_token_ids
        generated: list[int] = []

        next_token = int(first_token_logits[0].argmax(dim=-1).item())
        cur_past = past_key_values
        last_pos = prepared.full_position_ids[..., -1:]  # [3, 1, 1] or [1, 1]
        attn_dtype = prepared.inputs["attention_mask"].dtype

        for step in range(max_new_tokens):
            if next_token in eos_ids:
                break
            generated.append(next_token)
            if len(generated) >= max_new_tokens:
                break

            cur_pos = prepared.seq_len + step
            next_input_ids = torch.tensor([[next_token]], dtype=torch.long, device=self.device)
            next_attn_mask = torch.ones((1, cur_pos + 1), dtype=attn_dtype, device=self.device)
            next_cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=self.device)
            next_pos_ids = last_pos + (step + 1)

            out = self.model(
                input_ids=next_input_ids,
                attention_mask=next_attn_mask,
                position_ids=next_pos_ids,
                past_key_values=cur_past,
                cache_position=next_cache_pos,
                use_cache=True,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
                logits_to_keep=1,
            )
            cur_past = out.past_key_values
            next_token = int(out.logits[0, -1, :].argmax(dim=-1).item())

        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        return GenerationResult(text=text, token_ids=generated, first_token_logits=first_token_logits)

    @torch.inference_mode()
    def generate_from_full_prefill(
        self,
        prefill: PrefillResult,
        prepared: PreparedPrompt,
        max_new_tokens: int = 32,
    ) -> GenerationResult:
        """Greedy decode directly from a fresh Pass 1 prefill without mutating `prefill.kv_list`."""
        cache = build_dynamic_cache(prefill.kv_list, device=self.device, config=self.model.config)
        return self.greedy_decode_from_cache(
            past_key_values=cache,
            first_token_logits=prefill.first_token_logits,
            prepared=prepared,
            max_new_tokens=max_new_tokens,
        )

    @torch.inference_mode()
    def generate_from_prefix_kv(
        self,
        prefix_cache: DynamicCache,
        prepared: PreparedPrompt,
        max_new_tokens: int = 32,
    ) -> GenerationResult:
        """Run suffix (question) prefill against a cached/spliced visual prefix KV [0, vis_end), then greedy decode.

        Because attention is strictly causal:
        - Tokens [0, vis_end) come from `prefix_cache` (full Frame 1 reuse in Pass 2, or C-refreshed/U-cached in Pass 3).
        - Suffix tokens [vis_end, seq_len) are freshly computed attending to `prefix_cache` with exact RoPE positions.
        - Passing Pass 1's untouched fresh prefix [0, vis_end) reproduces Pass 1 identically (verified in tests).
        """
        vis_end = prepared.vis_end
        seq_len = prepared.seq_len
        if vis_end >= seq_len:
            raise ValueError(f"Expected suffix tokens after visual span, got vis_end={vis_end}, seq_len={seq_len}")

        suffix_input_ids = prepared.inputs["input_ids"][:, vis_end:]
        suffix_attn_mask = torch.ones(
            (1, seq_len), dtype=prepared.inputs["attention_mask"].dtype, device=self.device
        )
        suffix_pos_ids = prepared.full_position_ids[..., vis_end:]
        suffix_cache_pos = torch.arange(vis_end, seq_len, dtype=torch.long, device=self.device)

        out = self.model(
            input_ids=suffix_input_ids,
            attention_mask=suffix_attn_mask,
            position_ids=suffix_pos_ids,
            past_key_values=prefix_cache,
            cache_position=suffix_cache_pos,
            use_cache=True,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
            logits_to_keep=1,
        )
        first_logits = out.logits[:, -1, :].detach().clone()
        return self.greedy_decode_from_cache(
            past_key_values=out.past_key_values,
            first_token_logits=first_logits,
            prepared=prepared,
            max_new_tokens=max_new_tokens,
        )
