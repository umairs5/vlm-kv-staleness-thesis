"""Frozen SmolVLM2-2.2B-Instruct adapter with fixed single-tile grid (do_image_splitting=False)."""

from __future__ import annotations

from typing import Any, Optional

from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from ..config import ModelSpec
from ..masks import build_smolvlm2_grid_spec
from .base import BaseVLMAdapter, PreparedPrompt, resolve_device, resolve_dtype


class SmolVLM2Adapter(BaseVLMAdapter):
    """Adapter for `HuggingFaceTB/SmolVLM2-2.2B-Instruct`."""

    llm_visual_attention_mask = "causal"
    vision_encoder_attention_mask = "bidirectional_full"

    @classmethod
    def from_pretrained(cls, spec: ModelSpec, device: Optional[str] = None) -> "SmolVLM2Adapter":
        dev = resolve_device(device)
        torch_dtype = resolve_dtype(spec.dtype, dev)

        processor = AutoProcessor.from_pretrained(spec.model_id)
        if hasattr(processor, "image_processor"):
            processor.image_processor.do_image_splitting = spec.smolvlm_do_image_splitting
            if hasattr(processor.image_processor, "max_image_size") and isinstance(
                processor.image_processor.max_image_size, dict
            ):
                processor.image_processor.max_image_size["longest_edge"] = spec.smolvlm_image_size
            if hasattr(processor.image_processor, "size") and isinstance(processor.image_processor.size, dict):
                processor.image_processor.size["longest_edge"] = spec.smolvlm_image_size

        model_kwargs: dict[str, Any] = {
            "attn_implementation": spec.attn_implementation,
            "low_cpu_mem_usage": True,
        }
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                spec.model_id,
                dtype=torch_dtype,
                **model_kwargs,
            )
        except TypeError:
            model = AutoModelForImageTextToText.from_pretrained(
                spec.model_id,
                torch_dtype=torch_dtype,
                **model_kwargs,
            )
        model.to(dev)
        model.eval()
        return cls(spec=spec, model=model, processor=processor, device=dev)

    def _vision_projector_module(self) -> torch.nn.Module:
        return self.model.model.connector

    def _reshape_vision_hook_output(self, output: Any, expected_n_vis: int) -> torch.Tensor:
        tensor = output[0] if isinstance(output, (tuple, list)) else output
        if tensor.ndim == 3:
            tensor = tensor.reshape(-1, tensor.shape[-1])
        if tensor.shape[0] != expected_n_vis:
            raise AssertionError(
                f"SmolVLM2 layer-0 visual embeds count ({tensor.shape[0]}) != expected N_vis ({expected_n_vis})"
            )
        return tensor

    def _resize_fixed_square(self, image: Image.Image) -> Image.Image:
        rgb = image.convert("RGB")
        sz = self.spec.smolvlm_image_size
        if rgb.size != (sz, sz):
            rgb = rgb.resize((sz, sz), resample=Image.Resampling.BICUBIC)
        return rgb

    def prepare_prompt(self, image: Image.Image, question: str) -> PreparedPrompt:
        fixed_img = self._resize_fixed_square(image)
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
            text=prompt_text,
            images=[fixed_img],
            return_tensors="pt",
        )
        inputs = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

        input_ids = inputs["input_ids"]
        seq_len = int(input_ids.shape[1])
        image_token_id = int(self.model.config.image_token_id)
        vis_indices = (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
        if vis_indices.numel() == 0:
            raise AssertionError(f"No image placeholder tokens (id={image_token_id}) found in SmolVLM2 input_ids.")

        vis_start = int(vis_indices[0].item())
        vis_end = int(vis_indices[-1].item()) + 1
        if vis_end - vis_start != int(vis_indices.numel()):
            raise AssertionError(
                "Expected contiguous single-tile visual token span in SmolVLM2 (ensure do_image_splitting=False)."
            )

        patch_size = int(getattr(self.model.config.vision_config, "patch_size", 14))
        scale_factor = int(getattr(self.model.config, "scale_factor", 3))
        # Read actual processed pixel_values spatial size [B, num_images, C, H, W]
        img_h = int(inputs["pixel_values"].shape[-2])
        img_w = int(inputs["pixel_values"].shape[-1])
        if img_h != img_w:
            raise AssertionError(f"Expected square single-tile SmolVLM2 input, got {img_h}x{img_w}")

        grid_spec = build_smolvlm2_grid_spec(
            image_size=img_h,
            patch_size=patch_size,
            scale_factor=scale_factor,
        )
        if grid_spec.num_tokens != int(vis_indices.numel()):
            raise AssertionError(
                f"SmolVLM2 grid token count ({grid_spec.num_tokens}) != visual placeholder count ({vis_indices.numel()})"
            )

        full_pos_ids = torch.arange(seq_len, dtype=torch.long, device=self.device).unsqueeze(0)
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
            rope_deltas=None,
        )
