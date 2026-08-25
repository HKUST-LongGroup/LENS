"""Qwen2-VL-2B backbone.

Reference config (Qwen/Qwen2-VL-2B-Instruct): hidden_size=1536, 28 layers, vision patch
14 with spatial-merge 2, so a 28x28 pixel block becomes one visual token.

Qwen2-VL is a native-dynamic-resolution model: the number and spatial arrangement of its
visual tokens follow the input resolution. ``model.backbone.native_resolution`` selects which
arrangement LENS reads the attention off:
  * false (default) -- square the image to ``image_hw`` (a multiple of 28) so the grid is a
    fixed ``(image_hw/28)^2`` block, e.g. 672 -> 24x24 = 576 tokens;
  * true            -- keep the processor's smart_resize resolution and reshape the attention
    along the variable grid it reports in ``image_grid_thw`` (see ``_native_image_layout``).

Loaded explicitly via ``Qwen2VLForConditionalGeneration`` (more robust than Auto across
transformers versions). Requires transformers >= 4.45.
"""

import torch

from .base import register_backbone
from .generic import GenericHFVLMBackbone


# One class handles every Qwen2-VL size: it loads by model_name and the fusion head reads
# dims from the model's own config. Registered under a generic name + per-size aliases.
@register_backbone("qwen2-vl")
@register_backbone("qwen2-vl-2b")
@register_backbone("qwen2-vl-7b")
class Qwen2VLBackbone(GenericHFVLMBackbone):
    image_token_str = "<|image_pad|>"
    # Qwen2-VL's decoder layer uses M-RoPE, so the fusion head must NOT be fed 1-D cumsum
    # position ids; pass None and let the (real) Qwen2-VL text model build its own.
    fusion_explicit_position_ids = False

    def _load(self, cfg):
        try:
            from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
        except ImportError as e:  # pragma: no cover - environment dependent
            raise ImportError(
                "Qwen2-VL needs a transformers version that ships "
                "Qwen2VLForConditionalGeneration (>= 4.45)."
            ) from e
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            cfg.model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=cfg.trust_remote_code,
            attn_implementation="eager"
        )
        processor = AutoProcessor.from_pretrained(
            cfg.model_name, trust_remote_code=cfg.trust_remote_code
        )
        return model, processor

    # NOTE: no _text_model / build_fusion_model override on purpose -- the generic base
    # locates the real Qwen2-VL text decoder (model.model.language_model on transformers
    # >= 4.49, model.model on older) and rebuilds a 2-layer copy of that SAME class, so the
    # fusion head genuinely mirrors a Qwen2-VL layer (M-RoPE included) and warm-start is an
    # exact same-class weight copy.

    def _fusion_pos_capture_hook(self):
        """Grab the 3-D M-RoPE position ids the Qwen2-VL forward passes to its text model, so
        the fusion head reuses the EXACT tensor -- no recompute, immune to get_rope_index
        signature drift. Hooks the inner text transformer's forward-pre for its ``position_ids``
        kwarg; ``encode`` removes the handle and falls back to ``_compute_fusion_position_ids``
        if nothing was captured."""
        target = self._text_model()  # the inner Qwen2-VL text decoder that receives position_ids

        def _grab(module, args, kwargs):
            pos = kwargs.get("position_ids", None)
            if pos is not None:
                self._fusion_position_ids = pos.detach()

        return target.register_forward_pre_hook(_grab, with_kwargs=True)

    # ---- naive dynamic resolution (model.backbone.native_resolution: true) --
    def _processor_native_kwargs(self):
        """Let Qwen2-VL's own preprocessing honour the pixel budget: its smart_resize picks a
        resolution whose patch count fits ``max_pixels`` (and rounds to a multiple of 28)."""
        if self.native_max_pixels:
            return {"max_pixels": int(self.native_max_pixels)}
        return {}

    def _native_image_layout(self, inputs, images, n_image_tokens):
        """Qwen2-VL keeps the image at (smart-resized) native resolution, so the number and
        arrangement of visual tokens VARY with the input: the processor reports the patch grid
        it produced in ``image_grid_thw`` = (t, gh, gw), and the vision tower merges every
        ``spatial_merge_size`` x ``spatial_merge_size`` patch block into one visual token. So
        the token grid is (gh / merge, gw / merge), row-major, with no base tile and no
        separator tokens -- we simply reshape the attention along that grid.
        """
        thw = inputs.get("image_grid_thw")
        if thw is None:
            raise ValueError(
                f"[{self.cfg.name}] the processor returned no 'image_grid_thw'; cannot "
                f"recover the dynamic-resolution token grid."
            )
        merge = int(getattr(getattr(self.model.config, "vision_config", None),
                            "spatial_merge_size", 2) or 2)
        _, gh, gw = (int(v) for v in thw[0].tolist())
        return {"grid": (gh // merge, gw // merge), "base_tokens": 0, "newline": False}

    def _get_rope_index_fn(self):
        # get_rope_index lives on the ForConditionalGeneration (<=4.48) or the inner
        # Qwen2VLModel (>=4.49). Find whichever exposes it.
        for obj in (self.model, getattr(self.model, "model", None)):
            if obj is not None and hasattr(obj, "get_rope_index"):
                return obj.get_rope_index
        return None

    def _compute_fusion_position_ids(self, inputs):
        """Real 3-D M-RoPE position ids for the fusion head. Falls back to None (fusion
        head then builds sequential ids) if get_rope_index is missing or its signature
        changed in this transformers version."""
        fn = self._get_rope_index_fn()
        if fn is None:
            return None
        try:
            position_ids, _ = fn(
                inputs["input_ids"],
                image_grid_thw=inputs.get("image_grid_thw"),
                attention_mask=inputs.get("attention_mask"),
            )
            return position_ids  # [3, batch, seq]
        except Exception as e:
            if not getattr(self, "_warned_rope", False):
                print(f"[{self.cfg.name}] get_rope_index failed ({e}); using 1-D position "
                      f"ids for the fusion head.")
                self._warned_rope = True
            return None
