"""Shared-depth decoder and token-wise stopping for Ouro.

Rui-Jie Zhu et al., https://arxiv.org/abs/2510.25741 (Sections 3 and 4).
https://huggingface.co/ByteDance/Ouro-1.4B/blob/7ea635b/modeling_ouro.py
"""

from contextlib import nullcontext
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache
from ....losses import LinearCrossEntropyLoss
from ....nn.rotary_decoder import (
    DecoderRMSNorm,
    GatedMLP,
    RotaryDecoderModel,
    RotaryForCausalLM,
    RotarySelfAttention,
    next_token_loss,
)
from .configuration_ouro import OuroConfig


@dataclass(frozen=True)
class OuroModelOutput:
    """The last axis of gate_logits and exit_probs indexes the shared stack visits."""

    loop_hidden_states: tuple[Tensor, ...]
    gate_logits: Tensor
    exit_probs: Tensor
    past_key_values: DecoderCache | None
    hidden_states: tuple[Tensor, ...]
    attentions: tuple[Tensor, ...]

    @property
    def last_hidden_state(self) -> Tensor:
        return self.loop_hidden_states[-1]


@dataclass(frozen=True)
class OuroCausalLMOutput(OuroModelOutput):
    logits: Tensor
    loss: Tensor | None
    exit_steps: Tensor | None


class OuroDecoderLayer(nn.Module):
    """Normalize each branch on both sides before adding its residual."""

    def __init__(self, config: OuroConfig, index: int):
        super().__init__()
        self.self_attn = RotarySelfAttention(config, index)
        self.mlp = GatedMLP(config)
        self.input_layernorm = DecoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.input_layernorm_2 = DecoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = DecoderRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm_2 = DecoderRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, states: Tensor, phases, **options):
        attention = self.self_attn(self.input_layernorm(states), phases, **options)
        states = states + self.input_layernorm_2(attention.states)
        update = self.mlp(self.post_attention_layernorm(states))
        return states + self.post_attention_layernorm_2(update), attention.cache, attention.probabilities


def _exit_probs(gate_logits: Tensor) -> Tensor:
    """Equation 3 assigns all surviving mass to the last step, even with one visit."""
    # The release rounds survival in the gate dtype at each step. In BF16
    # this can change the first CDF crossing even for a threshold of one.
    remaining = torch.ones_like(gate_logits[..., 0])
    masses = []
    for hazard in gate_logits[..., :-1].sigmoid().unbind(-1):
        masses.append(remaining * hazard)
        remaining = remaining * (1 - hazard)
    return torch.stack([*masses, remaining], dim=-1)


class OuroModel(RotaryDecoderModel):
    """Reuse one physical stack and carry its normalized output into the next step."""

    config_class = OuroConfig
    layer_class = OuroDecoderLayer

    def __init__(self, config: OuroConfig):
        super().__init__(config)
        self.early_exit_gate = nn.Linear(config.hidden_size, 1)
        self._initialize(self.early_exit_gate)

    def _offset(self, batch: int, cache: DecoderCache | None) -> int:
        if cache is None:
            return 0
        visits = self.config.total_ut_steps * len(self.layers)
        if (not isinstance(cache, DecoderCache) or cache.owner is not self._cache_owner
                or cache.batch_size != batch or cache.length < 1 or len(cache.layers) != visits):
            raise ValueError("Expected a matching cache with one entry per layer visit")
        return cache.length

    def inspect(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: DecoderCache | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        output_attentions: bool = False,
        gate_only: bool = False,
    ) -> OuroModelOutput:
        """Expose loop boundaries and optionally every layer input and attention map."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if input_ids is not None and (input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.long)):
            raise ValueError("Expected integer input_ids of shape [batch, time]")
        # Stage II needs the complete trajectory but no backbone gradients.
        with torch.no_grad() if gate_only else nullcontext():
            states = self.embed_tokens(input_ids) if input_ids is not None else inputs_embeds
            if states.ndim != 3 or states.size(-1) != self.config.hidden_size or not states.numel():
                raise ValueError("Expected nonempty states of shape [batch, time, hidden_size]")
            batch, length, _ = states.shape
            offset = self._offset(batch, past_key_values)
            if attention_mask is not None and (
                attention_mask.shape != (batch, offset + length) or attention_mask.device != states.device
                or not ((attention_mask == 0) | (attention_mask == 1)).all()
            ):
                raise ValueError("Expected a binary attention mask covering the prefix and suffix")
            if position_ids is None:
                position_ids = torch.arange(offset, offset + length, device=states.device)[None]
            elif (position_ids.shape not in ((batch, length), (1, length)) or position_ids.device != states.device
                  or position_ids.dtype not in (torch.int32, torch.long)):
                raise ValueError("Expected integer position_ids for the current suffix")
            phases = self.rotary_emb(position_ids, states.dtype)
            recompute = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
            if recompute and (use_cache or past_key_values is not None):
                raise ValueError("Gradient checkpointing requires a cache-free training pass")

            loops, history, attentions, snapshots = [], [], [], []
            for step in range(self.config.total_ut_steps):
                for index, layer in enumerate(self.layers):
                    if output_hidden_states:
                        history.append(states)
                    visit = step * len(self.layers) + index
                    prefix = None if past_key_values is None else past_key_values.layers[visit]
                    options = dict(offset=offset, prefix=prefix, attention_mask=attention_mask,
                                   use_cache=use_cache, output_attentions=output_attentions)
                    if recompute:
                        states, snapshot, weights = checkpoint(layer, states, phases, use_reentrant=False, **options)
                    else:
                        states, snapshot, weights = layer(states, phases, **options)
                    if use_cache:
                        snapshots.append(snapshot)
                    if output_attentions:
                        attentions.append(weights)
                states = self.norm(states)
                loops.append(states)
            if output_hidden_states:
                history.append(states)

        cache = DecoderCache(self._cache_owner, offset + length, batch, tuple(snapshots)) if use_cache else None
        gates = torch.cat([self.early_exit_gate(hidden) for hidden in loops], dim=-1)
        return OuroModelOutput(tuple(loops), gates, _exit_probs(gates), cache, tuple(history), tuple(attentions))


def _select_exit(
    result: OuroModelOutput,
    config: OuroConfig,
    *,
    exit_at_step: int | None = None,
    exit_threshold: float | Tensor | None = None,
    use_weighted_exit: bool = False,
) -> tuple[Tensor | None, Tensor | None]:
    """Resolve the release's fixed, quantile, weighted and final readouts in order."""
    step = config.early_exit_step if exit_at_step is None else exit_at_step
    threshold = config.early_exit_threshold if exit_threshold is None else exit_threshold
    hidden = result.loop_hidden_states
    probs = result.exit_probs
    if isinstance(threshold, Tensor):
        config.validate_exit(step, None)
        threshold = threshold.to(probs.device)
        if threshold.shape == probs.shape[:2]:
            threshold = threshold.unsqueeze(-1)
        if (threshold.ndim and threshold.shape != probs[..., :1].shape) or not (
            (threshold >= 0) & (threshold <= 1)
        ).all():
            raise ValueError("Expected scalar or per-token thresholds in [0, 1]")
    else:
        config.validate_exit(step, threshold)
    if step is None and threshold is not None:
        # Counting earlier failed thresholds also handles roundoff at the final step.
        steps = (probs.cumsum(-1)[..., :-1] < threshold).sum(-1)
        selected = hidden[-1]
        for index, current in enumerate(hidden[:-1]):
            selected = torch.where((steps == index).unsqueeze(-1), current, selected)
        return selected, steps
    if step is None and use_weighted_exit:
        return None, None
    step = len(hidden) - 1 if step is None else step
    return hidden[step], torch.full_like(probs[..., 0], step, dtype=torch.long)


def _weighted_sum(result: OuroModelOutput, project, keep: int = 0) -> Tensor:
    """Accumulate one projection at a time without a [batch, time, steps, vocab] stack."""
    total = 0
    for hidden, weight in zip(result.loop_hidden_states, result.exit_probs.unbind(-1)):
        values = project(hidden[:, -keep:])
        total = total + values * weight[:, -keep:].unsqueeze(-1).to(values.dtype)
    return total


class OuroForCausalLM(RotaryForCausalLM):
    """Shared LM head with the released label loss and both paper objectives."""

    config_class = OuroConfig
    backbone_class = OuroModel

    def _read_hidden(self, tokens, cache=None, *, use_cache=False, exit_at_step=None,
                     exit_threshold=None, use_weighted_exit=False, **options):
        result = self.model.inspect(tokens, past_key_values=cache, use_cache=use_cache, **options)
        states, _ = _select_exit(result, self.config, exit_at_step=exit_at_step,
                                 exit_threshold=exit_threshold, use_weighted_exit=use_weighted_exit)
        if states is None:
            states = _weighted_sum(result, lambda hidden: hidden)
        return states, result.past_key_values

    def encode(self, tokens: Tensor, **options) -> Tensor:
        """Apply the same exit policy to cached and uncached generation."""
        return self._read_hidden(tokens, **options)[0]

    @torch.no_grad()
    def decode_hidden(self, tokens: Tensor, cache: DecoderCache | None = None, **options):
        return self._read_hidden(tokens, cache, use_cache=True, **options)

    @torch.no_grad()
    def decode(self, tokens: Tensor, cache: DecoderCache | None = None, **options):
        result = self.inspect(tokens, past_key_values=cache, use_cache=True, **options)
        return result.logits, result.past_key_values

    def forward(self, input_ids: Tensor | None = None, **options) -> Tensor:
        return self.inspect(input_ids, **options).logits

    def inspect(
        self,
        input_ids: Tensor | None = None,
        *,
        labels: Tensor | None = None,
        exit_at_step: int | None = None,
        exit_threshold: float | Tensor | None = None,
        use_weighted_exit: bool = False,
        logits_to_keep: int = 0,
        **options,
    ) -> OuroCausalLMOutput:
        """With labels, ByteDance always uses cross-entropy on the expected logits."""
        if type(logits_to_keep) is not int or logits_to_keep < 0 or (labels is not None and logits_to_keep):
            raise ValueError("Expected a nonnegative logits suffix length, zero for training")
        result = self.model.inspect(input_ids, **options)
        selected = steps = None
        if labels is None:
            selected, steps = _select_exit(result, self.config, exit_at_step=exit_at_step,
                                           exit_threshold=exit_threshold, use_weighted_exit=use_weighted_exit)
        if selected is None:
            logits = _weighted_sum(result, self.lm_head, logits_to_keep)
        else:
            logits = self.lm_head(selected[:, -logits_to_keep:])
        loss = None if labels is None else next_token_loss(logits, labels)
        return OuroCausalLMOutput(**vars(result), logits=logits, loss=loss, exit_steps=steps)

    def loss(
        self,
        tokens: Tensor,
        labels: Tensor | None = None,
        *,
        loss_mode: str = "weighted",
        beta: float = 0.05,
        backend: str = "dense",
        token_chunk_size: int = 256,
        vocab_chunk_size: int = 4096,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Use unshifted labels with -100 masking for weighted, pretrain or adaptive loss."""
        labels = tokens.long() if labels is None else labels
        options = dict(attention_mask=attention_mask, position_ids=position_ids)
        if backend not in ("dense", "tiled", "cuda"):
            raise ValueError("Expected dense, tiled or cuda loss")
        policy = None
        if backend != "dense":
            policy = LinearCrossEntropyLoss(
                token_chunk_size, vocab_chunk_size, backend="cuda" if backend == "cuda" else "torch",
            )
        if loss_mode == "weighted" and policy is None:
            return self.inspect(tokens, labels=labels, **options).loss
        if loss_mode not in ("weighted", "pretrain", "adaptive"):
            raise ValueError("Expected weighted, pretrain or adaptive loss_mode")
        if labels.shape != tokens.shape or labels.dtype != torch.long or tokens.ndim != 2 or tokens.size(1) < 2:
            raise ValueError("Expected unshifted int64 labels with at least two positions")
        if not 0 <= beta < math.inf:
            raise ValueError("Expected a finite nonnegative entropy coefficient")
        adaptive = loss_mode == "adaptive"
        if adaptive and self.config.total_ut_steps < 2:
            raise ValueError("Adaptive gate training requires at least two steps")
        result = self.model.inspect(tokens, gate_only=adaptive, **options)
        if loss_mode == "weighted":
            # The same bias-free linear head applies to every visit. Move
            # the probability-weighted sum before projection to avoid T
            # dense vocabulary tensors. This changes rounding in low precision.
            hidden = _weighted_sum(result, lambda h: h)
            return policy.causal(hidden, self.lm_head, labels)
        targets = labels[:, 1:]
        valid = targets.ne(-100)
        with torch.no_grad() if adaptive else nullcontext():
            losses = torch.stack([
                (F.cross_entropy(self.lm_head(h[:, :-1]).float().transpose(1, 2), targets, reduction="none")
                 if policy is None else policy(h[:, :-1], self.lm_head, targets, reduction="none"))
                for h in result.loop_hidden_states
            ], dim=-1)

        if adaptive:
            # Equations 5-6 supervise continuation at t using the gain from t-1 to t.
            # The printed objective sums t=2..T and divides by T.
            improvement = (-losses.diff(dim=-1)).clamp_min(0)
            target = torch.sigmoid(50. * (improvement - 0.005))
            continuation = -result.gate_logits[:, :-1, 1:].float()
            bce = F.binary_cross_entropy_with_logits(continuation, target, reduction="none")
            per_token = bce.sum(-1) / self.config.total_ut_steps
        else:
            # Equation 4 weights token NLLs before reduction and rewards entropy.
            probs = result.exit_probs[:, :-1].float()
            log_probs = probs.clamp_min(torch.finfo(probs.dtype).tiny).log()
            per_token = (probs * (losses + beta * log_probs)).sum(-1)
        return per_token.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)
