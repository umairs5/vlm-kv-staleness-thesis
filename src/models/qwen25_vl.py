"""Frozen Qwen2.5-VL-3B-Instruct adapter with fixed aligned token grid and 3D M-RoPE support."""

from __future__ import annotations

from typing import Any, Optional

from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from ..config import ModelSpec
from ..masks import build_qwen25_grid_spec
from .base import BaseVLMAdapter, PreparedPrompt, resolve_device, resolve_dtype


class Qwen25VLAdapter(BaseVLMAdapter):
    """Adapter for `Qwen/Qwen2.5-VL-3B-Instruct` (and compatible Qwen2.5-VL checkpoints)."""

    llm_visual_attention_mask = "causal"
    vision_encoder_attention_mask = "bidirectional_window_and_full"

    @classmethod
    def from_pretrained(cls, spec: ModelSpec, device: Optional[str] = None) -> "Qwen25VLAdapter":
        dev = resolve_device(device)
        torch_dtype = resolve_dtype(spec.dtype, dev)

        # Enforce fixed min_pixels == max_pixels so Frame 1 and Frame 2 always produce identical token grids.
        processor = AutoProcessor.from_pretrained(
            spec.model_id,
            min_pixels=spec.fixed_pixels,
            max_pixels=spec.fixed_pixels,
        )
        # Keep image_processor size dict synced as well (transformers 4.49 - 4.57+)
        if hasattr(processor, "image_processor"):
            processor.image_processor.min_pixels = spec.fixed_pixels
            processor.image_processor.max_pixels = spec.fixed_pixels
            if hasattr(processor.image_processor, "size") and isinstance(processor.image_processor.size, dict):
                processor.image_processor.size["shortest_edge"] = spec.fixed_pixels
                processor.image_processor.size["longest_edge"] = spec.fixed_pixels

        model_kwargs: dict[str, Any] = {
            "attn_implementation": spec.attn_implementation,
            "low_cpu_mem_usage": True,
        }
        # Support both `dtype=` (transformers >=4.56) and `torch_dtype=` (4.49-4.55)
        try:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                spec.model_id,
                dtype=torch_dtype,
                **model_kwargs,
            )
        except TypeError:
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                spec.model_id,
                torch_dtype=torch_dtype,
                **model_kwargs,
            )
        model.to(dev)
        model.eval()
        return cls(spec=spec, model=model, processor=processor, device=dev)

    def _vision_projector_module(self) -> torch.nn.Module:
        return self.model.visual

    def _reshape_vision_hook_output(self, output: Any, expected_n_vis: int) -> torch.Tensor:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        if tensor.ndim == 3:
            tensor = tensor.reshape(-1, tensor.shape[-1])
        if tensor.shape[0] != expected_n_vis:
            raise AssertionError(
                f"Qwen2.5-VL layer-0 visual embeds count ({tensor.shape[0]}) != expected N_vis ({expected_n_vis})"
            )
        return tensor

    def _resize_fixed_canvas(self, image: Image.Image) -> Image.Image:
        """Pre-resize to fixed (fixed_width, fixed_height) divisible by patch_size * merge_size."""
        rgb = image.convert("RGB")
        target = (self.spec.fixed_width, self.spec.fixed_height)
        if rgb.size != target:
            rgb = rgb.resize(target, resample=Image.Resampling.BICUBIC)
        return rgb

    def prepare_prompt(self, image: Image.Image, question: str) -> PreparedPrompt:
        fixed_img = self._resize_fixed_canvas(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            }
        ]
        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        batch = self.processor(
            text=[prompt_text],
            images=[fixed_img],
            padding=False,
            return_tensors="pt",
        )
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        input_ids = inputs["input_ids"]
        seq_len = int(input_ids.shape[1])
        image_token_id = int(self.model.config.image_token_id)
        vis_indices = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
        if vis_indices.numel() == 0:
            raise AssertionError(f"No image placeholder tokens (id={image_token_id}) found in Qwen2.5-VL input_ids.")

        vis_start = int(vis_indices[0].item())
        vis_end = int(vis_indices[-1].item()) + 1
        if vis_end - vis_start != int(vis_indices.numel()):
            raise AssertionError("Expected contiguous single-image visual token span in Qwen2.5-VL.")

        thw = inputs["image_grid_thw"][0].detach().cpu().tolist()
        patch_size = int(getattr(self.model.config.vision_config, "patch_size", 14))
        merge_size = int(getattr(self.model.config.vision_config, "spatial_merge_size", 2))
        grid_spec = build_qwen25_grid_spec(thw, patch_size=patch_size, merge_size=merge_size)
        if grid_spec.num_tokens != int(vis_indices.numel()):
            raise AssertionError(
                f"Grid token count ({grid_spec.num_tokens}) != visual placeholder count ({vis_indices.numel()})"
            )

        # Compute exact 3D M-RoPE position_ids [3, 1, seq_len] and rope_deltas
        full_pos_ids, rope_deltas = self.model.model.get_rope_index(
            input_ids=input_ids,
            image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs["attention_mask"],
        )
        full_pos_ids = full_pos_ids.to(self.device)
        rope_deltas = rope_deltas.to(self.device)

        question_indices = self._find_question_indices(input_ids, vis_end=vis_end, question=question)

        return PreparedPrompt(
            inputs=inputs,
            grid_spec=grid_spec,
            vis_indices=vis_indices,
            vis_start=vis_start,
            vis_end=vis_end,
            question_indices=question_indices,
            last_prompt_idx=seq_len - 1,
            seq_len=seq_len,
            full_position_ids=full_pos_ids,
            rope_deltas=rope_deltas,
        )
