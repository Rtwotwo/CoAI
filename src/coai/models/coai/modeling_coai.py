"""CoAI decoder building blocks, backbone and language modeling head."""

import torch
from torch import Tensor, nn
from torch.nn.functional import cross_entropy

from ...generation import GenerationMixin
from ...modeling_utils import PreTrainedModel
from ...nn import (
    DecoderCache, FeedForward, GatedLoopAttention, HyperConnection, LoopAttention,
    MixtureLoopAttention, MixtureOfExperts, NGramMemory, RMSNorm, Routing,
)
from ...nn.cache import LayerCache
from .attention_factory import build_attention
from .configuration_coai import CoAIConfig, Mixer


class DecoderBlock(nn.Module):
    """Pre-norm residual block with independently configurable attention depth."""

    def __init__(self, config: CoAIConfig, pattern: Mixer, index: int = 0, *, expert_group=None):
        super().__init__()
        self.pattern = pattern
        self.share_routes = pattern in ("csa", "csa_reuse", "indexed_mla", "indexed_mla_reuse")
        self.lookahead = config.index_lookahead
        attention = build_attention(config, pattern, index)
        def connection() -> HyperConnection | None:
            if config.residual_streams == 1:
                return None
            return HyperConnection(config.dim, config.residual_streams, config.sinkhorn_iterations)

        arguments = (attention, RMSNorm(config.dim), config.attention_steps, connection())
        if config.loop_mode == "gated":
            self.attention = GatedLoopAttention(*arguments, dim=config.dim)
        elif config.loop_mode == "mixture":
            self.attention = MixtureLoopAttention(*arguments, dim=config.dim)
        else:
            self.attention = LoopAttention(*arguments)
        self.ffn_connection = connection()
        self.norm = RMSNorm(config.dim)
        if config.experts == 1 or index < config.dense_layers:
            self.ffn = FeedForward(config.dim, config.hidden_dim, config.activation)
        else:
            self.ffn = MixtureOfExperts(
                config.dim, config.expert_hidden_dim or config.hidden_dim, config.experts,
                config.active_experts, config.activation, config.shared_expert,
                routing=config.routing, group=expert_group, gate_shared=config.gate_shared_expert,
            )

    def forward(self, states: Tensor, routes: list[Tensor] | None = None,
                caches: list[LayerCache] | None = None,
                diagnostics: list[Routing] | None = None, *,
                earlier: list[Tensor] | None = None,
                index_losses: list[Tensor] | None = None) -> Tensor:
        """Mix tokens before applying the token-wise residual update."""
        options = {"routes": routes} if self.share_routes else {}
        if self.pattern in ("v4_csa", "v4_hca", "indexed_mla", "indexed_mla_reuse", "msa2"):
            options["index_losses"] = index_losses
        if self.pattern == "msa2" and earlier is not None and len(earlier) >= self.lookahead:
            options["index_inputs"] = earlier[0]
        states = self.attention(states, caches=caches, **options)
        if earlier is not None:
            # A layer n indexer can use the pre-FFN stream from n - lookahead.
            # Never carry these features across requests or tied stack passes.
            earlier.append(states.mean(-2) if states.ndim == 4 else states)
            if len(earlier) > self.lookahead:
                earlier.pop(0)
        if self.ffn_connection is not None:
            merged, bypass, write = self.ffn_connection(states)
            normalized = self.norm(merged)
        else:
            normalized = self.norm(states)
        if isinstance(self.ffn, MixtureOfExperts):
            update = self.ffn(normalized, diagnostics=diagnostics)
        else:
            update = self.ffn(normalized)
        if self.ffn_connection is not None:
            return bypass + write * update.unsqueeze(-2)
        return states + update


class CoAIModel(PreTrainedModel):
    """Hybrid backbone without a vocabulary head."""

    config_class = CoAIConfig

    def __init__(self, config: CoAIConfig, *, expert_group=None):
        super().__init__(config)
        self._cache_owner = object()
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.ngram = NGramMemory(config.dim, config.ngram) if config.ngram is not None else None
        self.blocks = nn.ModuleList(
            DecoderBlock(config, config.patterns[index % len(config.patterns)], index,
                         expert_group=expert_group)
            for index in range(config.layers)
        )
        self.norm = RMSNorm(config.dim)
        nn.init.normal_(self.embedding.weight, std=0.02)

    def embed_tokens(self, tokens: Tensor, cache: LayerCache | None = None) -> Tensor:
        """Embed text IDs with optional causal lookup before residual stream expansion."""
        embeddings = self.embedding(tokens)
        if self.ngram is not None:
            embeddings = self.ngram(tokens, embeddings, cache)
        return embeddings

    def encode(self, tokens: Tensor, *, diagnostics: list[Routing] | None = None) -> Tensor:
        """Return normalized hidden states for language or value heads."""
        if tokens.ndim != 2 or tokens.size(1) == 0:
            raise ValueError("Expected [batch, time] token IDs with nonempty time")
        return self.encode_embeddings(self.embed_tokens(tokens), diagnostics=diagnostics)

    def encode_embeddings(self, states: Tensor, caches: list[LayerCache] | None = None,
                          diagnostics: list[Routing] | None = None,
                          index_losses: list[Tensor] | None = None) -> Tensor:
        """Run the stack over precomputed embeddings, including possible image prefixes."""
        index = 0
        steps = self.config.attention_steps
        streams = self.config.residual_streams
        if streams > 1:
            states = states.unsqueeze(-2).expand(-1, -1, streams, -1)
        for _ in range(self.config.depth_steps):
            routes = [] if "csa_reuse" in self.config.patterns else None
            indices = [] if "indexed_mla_reuse" in self.config.patterns else None
            earlier = [] if "msa2" in self.config.patterns and self.config.index_lookahead else None
            for block in self.blocks:
                active = None if caches is None else caches[index:index + steps]
                shared = indices if block.pattern.startswith("indexed_mla") else routes
                states = block(states, shared, active, diagnostics, earlier=earlier, index_losses=index_losses)
                index += steps
        if streams > 1:
            states = states.mean(-2)
        return self.norm(states)

    @torch.no_grad()
    def decode_hidden(self, tokens: Tensor, cache: DecoderCache | None = None) -> tuple[Tensor, DecoderCache]:
        """Consume only the new suffix and return hidden states and a new snapshot.

        Discard snapshots whenever parameters, precision or device placement
        change. No input cache is modified, including on failed decode calls.
        """
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Expected nonempty [batch, time] tokens")
        count = self.config.layers * self.config.depth_steps * self.config.attention_steps
        if cache is not None:
            if cache.owner is not self._cache_owner or cache.batch_size != tokens.size(0):
                raise ValueError("Cache belongs to a different model or batch")
            if len(cache.layers) != count:
                raise ValueError("Invalid logical layer count")
        offset = cache.length if cache is not None else 0
        layers = [
            LayerCache(cache.layers[index] if cache is not None else {}, offset)
            for index in range(count)
        ]
        states = self.encode_embeddings(self.embed_tokens(tokens, layers[0]), layers)
        snapshot = DecoderCache(
            self._cache_owner, offset + tokens.size(1), tokens.size(0),
            tuple(layer.current for layer in layers),
        )
        return states, snapshot

    def forward(self, tokens: Tensor, *, diagnostics: list[Routing] | None = None) -> Tensor:
        """Expose last hidden states for feature extraction or custom tasks."""
        return self.encode(tokens, diagnostics=diagnostics)


class CoAIForCausalLM(GenerationMixin, CoAIModel):
    """Language modeling head preserving the original flat parameter names."""

    def __init__(self, config: CoAIConfig, *, expert_group=None):
        super().__init__(config, expert_group=expert_group)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.output.weight = self.embedding.weight

    @torch.no_grad()
    def decode(self, tokens: Tensor, cache: DecoderCache | None = None) -> tuple[Tensor, DecoderCache]:
        """Return vocabulary logits for a token suffix together with the extended snapshot."""
        states, snapshot = self.decode_hidden(tokens, cache)
        return self.output(states), snapshot

    def forward(self, tokens: Tensor, *, diagnostics: list[Routing] | None = None) -> Tensor:
        """Return unnormalized next-token logits [batch, time, vocabulary]."""
        return self.output(self.encode(tokens, diagnostics=diagnostics))

    def loss(self, tokens: Tensor, labels: Tensor | None = None, *,
             balance_coef: float = 0.0, z_coef: float = 0.0,
             index_coef: float = 0.0,
             diagnostics: list[Routing] | None = None) -> Tensor:
        """Shift aligned labels internally; use -100 for ignored target tokens."""
        labels = tokens if labels is None else labels
        if labels.shape != tokens.shape or tokens.size(1) < 2:
            raise ValueError("Expected aligned sequences of at least two tokens")
        targets = labels[:, 1:].reshape(-1)
        records = [] if diagnostics is not None or balance_coef or z_coef else None
        if not 0 <= index_coef < float("inf"):
            raise ValueError("Index distillation weight must be finite and nonnegative")
        index_losses = []
        if index_coef:
            states = self.encode_embeddings(
                self.embed_tokens(tokens[:, :-1]), diagnostics=records, index_losses=index_losses,
            )
            logits = self.output(states).flatten(0, 1)
        else:
            logits = self(tokens[:, :-1], diagnostics=records).flatten(0, 1)
        total = cross_entropy(logits.float(), targets, reduction="sum")
        loss = total / targets.ne(-100).sum().clamp_min(1)
        if index_losses:
            loss = loss + index_coef * torch.stack(index_losses).mean()
        if records:
            if diagnostics is not None:
                diagnostics.extend(records)
            loss = loss + torch.stack([
                balance_coef * item.balance_loss + z_coef * item.z_loss for item in records
            ]).mean()
        return loss

CausalLM = CoAIForCausalLM
