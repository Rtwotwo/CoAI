"""Shared text continuations for causal Qwen vision-language decoders.

The language layers own the projections and any per-head normalization.
Each family supplies its own rotary band assignment. This avoids a second
copy of the projection or rotary code for shared-context evaluation.

References
https://arxiv.org/abs/2402.05099
https://arxiv.org/abs/2502.13923
https://arxiv.org/abs/2511.21631
"""

import torch
from torch import Tensor

from ..nn.attention.autoregressive import shared_prefix_attention
from .branches import BranchPrefill, branch_context
from .multimodal import MultimodalCache


class RotaryBranchMixin:
    """Branch after all media have been fused into a causal decoder cache.

    The host supplies a language_model with pre-normalized attention,
    residual SwiGLU blocks and a static _branch_phases function. Local
    windows trim physical history without changing the logical next
    coordinate of a rotary embedding.
    """

    @torch.no_grad()
    def branch_logits(
        self, tokens: Tensor, cache: MultimodalCache, *, attention_mask: Tensor | None = None,
        tile_size: int = 128,
    ) -> Tensor:
        """Evaluate text continuations without duplicating or appending to prompt KV.

        Input shape is [batch, candidates, time]. Logits at time t predict
        the token at t+1. Use the prefill logits for the first answer token.
        For resumable branches use branch_prefill.
        See https://arxiv.org/abs/2402.05099 for the prefix decomposition.
        """
        return self._branches(tokens, cache, attention_mask, tile_size, retain=False)

    @torch.no_grad()
    def branch_prefill(self, tokens, cache, *, attention_mask=None, tile_size=128) -> BranchPrefill:
        """Return next logits and private KV for right-padded text branches.

        The prompt stays read-only. Use MultimodalHarness.fork to schedule
        different request lengths and issue isolated decoder snapshots.
        """
        return self._branches(tokens, cache, attention_mask, tile_size, retain=True)

    def _branches(self, tokens, cache, attention_mask, tile_size, *, retain, past=None):
        decoder = self.model.language_model
        if self.training:
            raise ValueError("Shared prefix scoring requires eval mode")
        if not isinstance(cache, MultimodalCache) or cache.kv.owner is not decoder.owner:
            raise ValueError("Cache belongs to a different model")
        if (tokens.ndim != 3 or not tokens.numel() or len(tokens) != cache.kv.batch_size
                or tokens.device != cache.key_mask.device or tokens.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Expected integer continuations [batch, candidates, time] on the cache device")
        valid = torch.ones_like(tokens, dtype=torch.bool) if attention_mask is None else attention_mask
        if valid.shape != tokens.shape or valid.dtype != torch.bool or valid.device != tokens.device:
            raise ValueError("Expected a boolean mask for each continuation")
        if ((tokens < 0) | (tokens >= self.config.vocab_size)
                | torch.isin(tokens, tokens.new_tensor(self.config.media_ids))).any():
            raise ValueError("Continuations must contain text IDs only")

        batch, choices, _ = tokens.shape
        steps = valid.long().cumsum(-1)
        origin, histories = branch_context(cache, valid, past)
        position = (origin + steps - 1).masked_fill(~valid, 1)
        positions = position.flatten(0, 1).unsqueeze(0).expand(3, -1, -1)
        states = decoder.embed_tokens(tokens.flatten(0, 1))
        phases = self._branch_phases(positions, decoder.config, states.dtype)
        layers, limits = [], []
        for block, history in zip(decoder.layers, histories, strict=True):
            attention = block.self_attn
            projected = attention.project(block.input_layernorm(states), phases)
            window = attention.window
            if retain:
                limits.append(None if window is None else window - 1)
                layers.append(dict(key=projected[1], value=projected[2]))
            # A window of one retains no keys. An explicit start avoids
            # the -0 slice that would otherwise reveal the whole prompt.
            first_key = cache.length - history["key"].size(2)
            mixed = shared_prefix_attention(
                *(x.unflatten(0, (batch, choices)) for x in projected),
                history["key"], history["value"], prefix_mask=cache.key_mask[:, first_key:],
                scale=attention.scaling, window=window, window_prefix=window is not None,
                suffix_mask=valid, private=history.get("private"), tile_size=tile_size,
            )
            merged = mixed.flatten(0, 1).transpose(1, 2).flatten(2)
            states = states + attention.o_proj(merged)
            states = states + block.mlp(block.post_attention_layernorm(states))
        if retain:
            return BranchPrefill.project(decoder.norm(states), valid, self.lm_head, layers, limits)
        return self.lm_head(decoder.norm(states)).unflatten(0, (batch, choices))
