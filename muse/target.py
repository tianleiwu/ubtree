"""Text-only Muse Glimmer target used by data tooling, replay evaluation, training and the harness.

The official Muse DFlash-2 serving contract (SGLang ``models/muse_glimmer.py`` and ``models/dflash.py``):

* draft block tokens are embedded with the *raw* target embedding rows (``embed_norm`` is not applied);
* draft unary logits are the *raw* ``lm_head`` outputs (the assistant config sets no multiplier/softcap);
* the target's true logits are ``softcap * tanh(multiplier * z / softcap)``.

Which residual-stream tensor feeds the drafter is configurable because SGLang's Muse path captures the
hidden state *entering* layer ``i`` while SpecForge's HF capture hooks the *output* of layer ``i``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import os

import torch
import torch.nn.functional as F
from torch import nn

# Override with MUSE_TARGET_PATH / MUSE_DRAFT_PATH (target and official DFlash-2 assistant folders).
DEFAULT_TARGET_PATH = os.environ.get("MUSE_TARGET_PATH", "/data/models/Muse-Glimmer-1.5-30B")
DEFAULT_DRAFT_PATH = os.environ.get("MUSE_DRAFT_PATH", "/data/models/Muse-Glimmer-1.5-30B-assistant")

CAPTURE_LAYER_INPUT = "layer_input"
CAPTURE_LAYER_OUTPUT = "layer_output"
CAPTURE_CONVENTIONS = (CAPTURE_LAYER_INPUT, CAPTURE_LAYER_OUTPUT)


@dataclass(frozen=True)
class LogitTransform:
    multiplier: float
    softcap: Optional[float]

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float() * self.multiplier
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits


class MuseTextTarget(nn.Module):
    """Wraps the HF text decoder and LM head of ``MuseGlimmerForConditionalGeneration``."""

    def __init__(self, language_model: nn.Module, lm_head: nn.Module, text_config) -> None:
        super().__init__()
        self.model = language_model
        self.lm_head = lm_head
        self.config = text_config
        self.logit_transform = LogitTransform(
            multiplier=float(text_config.output_multiplier),
            softcap=(
                float(text_config.final_logit_softcapping)
                if text_config.final_logit_softcapping
                else None
            ),
        )

    @property
    def layers(self):
        return self.model.layers

    @property
    def num_layers(self) -> int:
        return len(self.model.layers)

    @property
    def device(self) -> torch.device:
        return self.lm_head.weight.device

    @property
    def embed_weight(self) -> torch.Tensor:
        return self.model.embed_tokens.weight

    def raw_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embedding rows without Muse's weightless ``embed_norm`` (the DFlash contract)."""

        return F.embedding(input_ids, self.embed_weight)

    def raw_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)

    def true_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.logit_transform(self.lm_head(hidden))

    @torch.no_grad()
    def forward_features(
        self,
        input_ids: torch.Tensor,
        layer_ids: Iterable[int],
        convention: str,
        *,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask=None,
        past_key_values=None,
        use_cache: bool = False,
    ):
        """Run the decoder and return ``(final_normed_hidden, aux_features, past_key_values)``.

        ``aux_features`` concatenates the captured residual stream of every requested layer on the last
        dimension, ordered like ``layer_ids``.
        """

        if convention not in CAPTURE_CONVENTIONS:
            raise ValueError(f"unknown capture convention {convention!r}")
        layer_ids = list(layer_ids)
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        try:
            for layer_id in layer_ids:
                layer = self.model.layers[layer_id]
                if convention == CAPTURE_LAYER_INPUT:

                    def pre_hook(_module, args, kwargs, index=layer_id):
                        hidden = args[0] if args else kwargs["hidden_states"]
                        captured[index] = hidden.detach()

                    hooks.append(layer.register_forward_pre_hook(pre_hook, with_kwargs=True))
                else:

                    def post_hook(_module, _args, output, index=layer_id):
                        hidden = output[0] if isinstance(output, tuple) else output
                        captured[index] = hidden.detach()

                    hooks.append(layer.register_forward_hook(post_hook))
            output = self.model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
        finally:
            for hook in hooks:
                hook.remove()
        aux = torch.cat([captured[i] for i in layer_ids], dim=-1)
        return output.last_hidden_state, aux, getattr(output, "past_key_values", None)


def load_muse_text_target(
    path: str = DEFAULT_TARGET_PATH,
    *,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "sdpa",
) -> MuseTextTarget:
    from transformers import AutoConfig, MuseGlimmerForConditionalGeneration

    config = AutoConfig.from_pretrained(path)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        path,
        config=config,
        dtype=dtype,
        device_map={"": str(device)},
        attn_implementation=attn_implementation,
    )
    model.eval()
    language_model = model.model.language_model
    lm_head = model.lm_head
    for name in ("vision_tower", "vision_adapter", "vision_projection"):
        if hasattr(model.model, name):
            setattr(model.model, name, None)
    target = MuseTextTarget(language_model, lm_head, config.text_config)
    target.requires_grad_(False)
    torch.cuda.empty_cache()
    return target
