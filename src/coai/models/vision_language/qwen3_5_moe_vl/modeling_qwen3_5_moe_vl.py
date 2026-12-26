"""Qwen3.5 MoE image, video and text conditioning with token-level routing.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/model.safetensors.index.json
"""

from dataclasses import dataclass, replace

from torch import Tensor
from torch.nn import functional as F

from ....losses import router_load_balancing_loss
from ...language.qwen3_5_moe import Qwen3_5MoeTextModel
from ..qwen3_5_vl.modeling_qwen3_5_vl import (
    Qwen3_5ForConditionalGeneration, Qwen3_5Loss, Qwen3_5Model, Qwen3_5Output,
)
from .configuration_qwen3_5_moe_vl import Qwen3_5MoeConfig


@dataclass(frozen=True)
class Qwen3_5MoeOutput(Qwen3_5Output):
    """Backbone diagnostics, optionally projected and supervised by the language head."""

    aux_loss: Tensor | None = None
    logits: Tensor | None = None
    loss: Tensor | None = None


@dataclass(frozen=True)
class Qwen3_5MoeLoss(Qwen3_5Loss):
    """Report the unweighted balancing objective alongside the supervised losses."""

    aux_loss: Tensor | None
    router_logits: tuple[Tensor, ...]


class Qwen3_5MoeModel(Qwen3_5Model):
    """Run the single visual merger and hybrid decoder with packed routed experts."""

    config_class = Qwen3_5MoeConfig
    text_model_class = Qwen3_5MoeTextModel

    def inspect(
        self, input_ids: Tensor, *, output_router_logits: bool | None = None, **inputs,
    ) -> Qwen3_5MoeOutput:
        """Optionally retain one [batch * length, experts] score matrix per layer.

        The 5.5.4 recorder returns full probabilities before top-k selection.
        Its balancing objective applies softmax to those recorded values.
        The attention mask includes visual context and excludes padding.
        Only newly processed columns participate after a cached prefix.
        """
        text = self.config.text_config
        capture = text.output_router_logits if output_router_logits is None else output_router_logits
        result = super().inspect(input_ids, output_router_logits=capture, **inputs)
        auxiliary = None
        if result.router_logits:
            mask = inputs.get("attention_mask")
            if mask is not None:
                mask = mask[:, -input_ids.size(1):]
            if inputs.get("past_key_values") is not None and mask is not None and not mask.any():
                # Every request is paused. There is no routing distribution to balance.
                auxiliary = sum(scores.sum() * 0. for scores in result.router_logits)
            else:
                auxiliary = router_load_balancing_loss(
                    result.router_logits, text.num_experts_per_tok, mask,
                    token_chunk_size=text.router_token_chunk_size,
                )
        return Qwen3_5MoeOutput(**vars(result), aux_loss=auxiliary)


class Qwen3_5MoeForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Predict text from mixed prompts, with optional router and draft supervision."""

    config_class = Qwen3_5MoeConfig
    backbone_class = Qwen3_5MoeModel

    @staticmethod
    def _make_mtp(text_config, depth):
        from .mtp import Qwen3_5MoeMTP

        return Qwen3_5MoeMTP(text_config, depth)

    def _with_routing(self, loss, result):
        if result.aux_loss is None:
            return loss
        return loss + self.config.text_config.router_aux_loss_coef * result.aux_loss

    def _loss_result(self, result, main, n_main, draft=None, n_draft=0, mtp_weight=0.):
        total = main if draft is None else main + mtp_weight * draft
        return Qwen3_5MoeLoss(
            self._with_routing(total, result), main, draft, n_main, n_draft,
            result.aux_loss, result.router_logits,
        )

    def inspect(
        self, input_ids: Tensor, *, labels: Tensor | None = None, output_router_logits: bool | None = None,
        logits_to_keep: int = 0, **inputs,
    ) -> Qwen3_5MoeOutput:
        """Return projected scores and optional shifted label loss in one decoder pass.

        A positive logits_to_keep restricts projection to the last physical
        columns. Use training_loss for tiled cross entropy or MTP supervision.
        """
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("Expected a nonnegative logits suffix length")
        if labels is not None:
            if logits_to_keep or inputs.get("past_key_values") is not None:
                raise ValueError("Label loss requires a complete sequence")
            valid, _, targets = self._targets(input_ids, labels, inputs.get("attention_mask"))
        result = self.model.inspect(input_ids, output_router_logits=output_router_logits, **inputs)
        logits = self.lm_head(result.last_hidden_state[:, -logits_to_keep:])
        loss = None
        if labels is not None:
            expected = targets[:, 1:].masked_fill(~valid[:, :-1], -100)
            total = F.cross_entropy(logits[:, :-1].float().flatten(0, 1), expected.flatten(), reduction="sum")
            loss = self._with_routing(total / expected.ne(-100).sum().clamp_min(1), result)
        return replace(result, logits=logits, loss=loss)
