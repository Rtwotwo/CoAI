"""Depth-recurrent Transformer with a fixed-depth, branchable decoding cache.

References
----------
Scaling up Test-Time Compute with Latent Reasoning
https://arxiv.org/abs/2502.05171
Parameter layout, initialization of the recurrent state and sandwich order
https://huggingface.co/tomg-group-umd/huginn-0125/blob/924bdfa5b3f6a4883977ca2f218f255ab991a952/raven_modeling_minimal.py

The stack is recurrent over *depth*. Time is still autoregressive. A core
weight is reused at each step, but the K/V projections at distinct steps
are functions of different latent states and must remain separate.
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ....cache_utils import DecoderCache, LayerCache
from ....checkpoint_utils import checkpoint_files, read_weights, save_weights
from ....generation.prefix.store import model_revision
from ....generation.utils import GenerationMixin
from ....losses import linear_cross_entropy
from ....modeling_utils import PreTrainedModel
from .configuration_huginn import HuginnConfig


# Keep the rollout policy local to the current request. A second model in
# the same process can continue to draw independent Gaussian latents.
_REPLAY_OWNERS = ContextVar("huginn_rollout_owners", default=frozenset())


def sample_depth(config: HuginnConfig, *, generator=None) -> tuple[int, int]:
    """Sample the total depth and the number of differentiable final visits.

    Use a CPU generator to make schedules independent of accelerator RNG.
    For distributed training broadcast the returned pair to all replicas.
    The Poisson draw is shifted by one to guarantee an active core.
    """
    window = config.mean_backprop_depth
    location = math.log(max(window, config.mean_recurrence)) - 0.125
    rate = torch.empty((), device="cpu").log_normal_(location, 0.5, generator=generator)
    total = 1 + int(torch.poisson(rate, generator=generator))
    return total, min(total, window)


@dataclass(frozen=True)
class HuginnCache(DecoderCache):
    """Read-only snapshots. Each layer holds [batch, heads, time, width]."""

    mask: Tensor
    num_steps: int
    revision: tuple

    def select(self, indices: Tensor):
        """Branch or reorder requests, including their historical padding."""
        sub = super().select(indices)
        return HuginnCache(self.owner, self.length, sub.batch_size, sub.layers,
                           self.mask.index_select(0, indices.to(self.mask.device)),
                           self.num_steps, self.revision)


@dataclass(frozen=True)
class HuginnOutput:
    """States before and after the coda, plus optional recurrent diagnostics."""

    last_hidden_state: Tensor
    latent_states: Tensor
    num_steps: int
    backward_steps: int
    past_key_values: HuginnCache | None
    recurrent_states: tuple[Tensor, ...]


def _phases(config, device=None):
    """Store real pairs so checkpoints match the public FP32 buffer layout."""
    bands = torch.arange(0, config.head_dim, 2, device=device, dtype=torch.float32)
    frequencies = 1.0 / (config.rope_base ** (bands / config.head_dim))
    positions = torch.arange(config.block_size, device=device, dtype=torch.float32)
    angles = torch.outer(positions, frequencies)
    return torch.stack((angles.cos(), angles.sin()), -1)[None, :, None]


def _rotate(x, phase):
    """Apply interleaved RoPE with a single cast back to the projection dtype."""
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    cosine, sine = phase.unbind(-1)
    pairs = torch.stack((real * cosine - imag * sine, real * sine + imag * cosine), -1)
    return pairs.flatten(-2).to(x.dtype)


class HuginnRMSNorm(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.eps = config.norm_eps
        self.weight = nn.Parameter(torch.ones(config.n_embd))

    def forward(self, hidden):
        work = hidden.float()
        inverse = (work.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return (work * inverse).to(hidden.dtype) * self.weight


class HuginnAttention(nn.Module):
    """Fused QKV with learned per-head offsets for Q and K before rotation."""

    def __init__(self, config):
        super().__init__()
        self.heads = config.n_heads
        self.backend = config.attention_backend
        self.Wqkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.qk_bias = (nn.Parameter(torch.zeros(2, 1, config.n_heads, config.head_dim))
                        if config.qk_bias else None)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, hidden, phase, allowed, slot=None):
        packed = self.Wqkv(hidden).unflatten(-1, (3, self.heads, -1))
        q, k, v = packed.unbind(2)
        if self.qk_bias is not None:
            q = (q + self.qk_bias[0]).to(q.dtype)
            k = (k + self.qk_bias[1]).to(k.dtype)
        q = _rotate(q, phase).transpose(1, 2)
        k = _rotate(k, phase).transpose(1, 2)
        v = v.transpose(1, 2)
        if slot is not None:
            # The packed projection may be much larger than a single view.
            # Give the first value cache independent, tightly packed storage.
            k = slot.append("key", k, axis=2)
            v = slot.append("value", v.clone() if not slot.offset else v, axis=2)
        if self.backend == "sdpa":
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, is_causal=allowed is None)
        else:
            scores = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.size(-1))
            if allowed is None:
                allowed = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
            # Padding queries before the first real key have an empty support.
            scores = scores.masked_fill(~allowed, -torch.inf)
            scores = scores.masked_fill(~allowed.any(-1, keepdim=True), 0.)
            weights = scores.softmax(-1).masked_fill(~allowed, 0.)
            y = weights.to(v.dtype) @ v
        return self.proj(y.transpose(1, 2).flatten(-2))


class HuginnMLP(nn.Module):
    """A single packed projection in gate, value order."""

    def __init__(self, config):
        super().__init__()
        self.fc = nn.Linear(config.n_embd, 2 * config.intermediate_size, bias=False)
        self.proj = nn.Linear(config.intermediate_size, config.n_embd, bias=False)

    def forward(self, hidden):
        gate, value = self.fc(hidden).chunk(2, dim=-1)
        return self.proj(F.silu(gate) * value)


class HuginnBlock(nn.Module):
    """Normalize on both sides of each residual update, with four distinct gains."""

    def __init__(self, config):
        super().__init__()
        self.norm_1 = HuginnRMSNorm(config)
        self.attn = HuginnAttention(config)
        self.norm_2 = HuginnRMSNorm(config)
        self.norm_3 = HuginnRMSNorm(config)
        self.mlp = HuginnMLP(config)
        self.norm_4 = HuginnRMSNorm(config)

    def forward(self, hidden, phase, allowed, slot=None):
        residual = hidden + self.attn(self.norm_1(hidden), phase, allowed, slot)
        hidden = self.norm_2(residual)
        return self.norm_4(hidden + self.mlp(self.norm_3(hidden)))


class _Stacks(nn.Module):
    """The unique parameters of the decoder, named as in the released shards."""

    def __init__(self, config):
        super().__init__()

        def stack(size):
            return nn.ModuleList(HuginnBlock(config) for _ in range(size))

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.prelude = stack(config.n_layers_in_prelude)
        self.adapter = nn.Linear(2 * config.n_embd, config.n_embd, bias=False)
        self.core_block = stack(config.n_layers_in_recurrent_block)
        self.coda = stack(config.n_layers_in_coda)
        self.ln_f = HuginnRMSNorm(config)


def _visibility(ids, mask, past, limit):
    """Return the complete key mask, local rotary coordinates and SDPA mask."""
    batch, length = ids.shape
    offset = 0 if past is None else past.length
    if mask is None:
        active = torch.ones_like(ids, dtype=torch.bool)
    else:
        if mask.device != ids.device or mask.ndim != 2 or mask.size(0) != batch:
            raise ValueError("Expected a colocated two-dimensional attention mask")
        if not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Expected a binary attention mask")
        if mask.size(1) == length:
            active = mask.bool()
        elif past is not None and mask.size(1) == length + offset:
            if not torch.equal(past.mask, mask[:, :offset].bool()):
                raise ValueError("Historical visibility cannot change")
            active = mask[:, offset:].bool()
        else:
            raise ValueError("Inconsistent attention mask length")
    full = active if past is None else torch.cat((past.mask, active), 1)
    counts = full.long().cumsum(1)
    if (counts[:, -1] > limit).any():
        raise ValueError("Prompt exceeds the position limit")
    positions = (counts[:, -length:] - 1).masked_fill(~active, 0)
    if offset == 0 and mask is None:
        return full, positions, None
    # A rectangular is_causal=True mask is top-left aligned. Offset suffix
    # queries explicitly so chunked decoding attends to the entire prefix.
    index = torch.arange(full.size(1), device=ids.device)
    triangle = index[None, :] <= index[offset:, None]
    return full, positions, triangle & full[:, None, None, :]


class HuginnModel(PreTrainedModel):
    """Prelude, shared core, coda and the two applications of the final gain."""

    config_class = HuginnConfig

    def __init__(self, config):
        super().__init__(config)
        self.transformer = _Stacks(config)
        self.owner = object()
        self.register_buffer("freqs_cis", _phases(config))
        residual_std = config.initializer_range / math.sqrt(2 * config.visits(config.mean_recurrence))
        for name, module in self.transformer.named_modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                scale = residual_std if name.endswith(".proj") else config.initializer_range
                nn.init.trunc_normal_(module.weight, std=scale, a=-3 * scale, b=3 * scale)

    def _apply(self, fn, *args, **kwargs):
        """Regenerate FP32 phases instead of widening rounded BF16 constants."""
        super()._apply(fn, *args, **kwargs)
        if self.freqs_cis.dtype != torch.float32:
            self.freqs_cis = _phases(self.config, self.freqs_cis.device)
        return self

    @property
    def embedding(self):
        return self.transformer.wte

    @contextmanager
    def policy_replay(self):
        """Use a fixed depth and zero initial states for on-policy scoring.

        CoAI rollouts store tokens, not per-token Gaussian noise. Resampling
        the noise during PPO or GRPO would change the behavior distribution
        even if no parameter has changed. The scope covers both the sampler
        and the differentiable rescoring path and leaves the config intact.
        """
        token = _REPLAY_OWNERS.set(_REPLAY_OWNERS.get() | {self.owner})
        try:
            yield self
        finally:
            _REPLAY_OWNERS.reset(token)

    def initialize_state(self, context: Tensor, *, generator=None) -> Tensor:
        """Draw independent truncated-normal states, or use deterministic zeros."""
        if self.config.state_init == "zero" or self.owner in _REPLAY_OWNERS.get():
            return torch.zeros_like(context)
        std = self.config.initializer_range
        states = torch.empty_like(context)
        # Inverse CDF sampling keeps generator support on PyTorch 2.5.
        bound = math.erf(3 / math.sqrt(2))
        noise = states.float().uniform_(-bound, bound, generator=generator)
        noise.erfinv_().mul_(std * math.sqrt(2))
        return noise.to(context.dtype) * math.sqrt(self.config.n_embd)

    def _schedule(self, num_steps, backward_steps, past, use_cache, generator):
        if num_steps is None:
            if past is not None:
                num_steps = past.num_steps
            elif self.training and not use_cache and self.owner not in _REPLAY_OWNERS.get():
                num_steps, _ = sample_depth(self.config, generator=generator)
            else:
                num_steps = self.config.mean_recurrence
        self.config.visits(num_steps)
        if backward_steps is None:
            backward_steps = min(num_steps, self.config.mean_backprop_depth)
        if type(backward_steps) is not int or not 0 <= backward_steps <= num_steps:
            raise ValueError("backward_steps must be between zero and num_steps")
        return num_steps, backward_steps if torch.is_grad_enabled() else 0

    def _validate_cache(self, past, batch, depth, device, revision):
        if past.owner is not self.owner or revision != past.revision:
            raise ValueError("Stale cache or different model")
        if past.num_steps != depth or len(past.layers) != self.config.visits(depth):
            raise ValueError("A cached prefix requires the original recurrent depth")
        if (past.batch_size != batch or past.mask.shape != (batch, past.length)
                or past.mask.dtype != torch.bool or past.mask.device != device):
            raise ValueError("Incompatible cache batch or mask")
        expected = (batch, self.config.n_heads, past.length, self.config.head_dim)
        for layer in past.layers:
            if set(layer) != {"key", "value"} or any(
                tensor.shape != expected or tensor.device != device for tensor in layer.values()
            ):
                raise ValueError("Invalid KV projection in cache")

    def inspect(
        self, input_ids=None, *, inputs_embeds=None, input_states=None, attention_mask=None,
        num_steps=None, backward_steps=None, past_key_values=None, use_cache=False,
        output_recurrent_states=False, generator=None, depth_generator=None,
    ) -> HuginnOutput:
        """Run a fixed or sampled number of complete recurrent stack visits.

        Args:
            inputs_embeds: Optional unscaled embedding vectors [B,T,D].
                Use exactly one of these or input_ids.
            input_states: Initial recurrent noise [B,T,D] for these columns.
                Supply slices of the same tensor to replay a stochastic run.
            num_steps: Depth override. Without one, train on the sampled depth
                and evaluate at the configured mean or the prefix depth.
            backward_steps: Differentiate through only these final iterations.
                The prelude still receives gradients through every live injection.
            generator: Generator on the embedding device for the initial state.
            depth_generator: Separate CPU generator for the depth sampler.
            use_cache: Return inference KV without retaining a gradient graph.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide either input_ids or inputs_embeds")
        if inputs_embeds is None:
            if input_ids.ndim != 2 or not input_ids.numel() or input_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("Expected nonempty integer [batch, time] inputs")
            inputs_embeds = self.embedding(input_ids)
        else:
            if (inputs_embeds.ndim != 3 or not inputs_embeds.numel()
                    or inputs_embeds.size(-1) != self.config.n_embd
                    or inputs_embeds.device != self.embedding.weight.device
                    or inputs_embeds.dtype != self.embedding.weight.dtype):
                raise ValueError("Expected unscaled embeddings matching the model")
            input_ids = inputs_embeds[..., 0]
        batch, _ = input_ids.shape
        past = past_key_values
        if past is not None and (not isinstance(past, HuginnCache) or not use_cache):
            raise ValueError("Provide a HuginnCache with use_cache=True")
        if use_cache and torch.is_grad_enabled():
            raise ValueError("Cache writes require no_grad or inference_mode")
        depth, live = self._schedule(num_steps, backward_steps, past, use_cache, depth_generator)
        revision = model_revision(self) if use_cache else ()
        if past is not None:
            self._validate_cache(past, batch, depth, input_ids.device, revision)
        visible, positions, allowed = _visibility(input_ids, attention_mask, past, self.config.block_size)
        phase = self.freqs_cis[0, positions]
        layers = []

        def run(stack, x):
            for block in stack:
                slot = None
                if use_cache:
                    previous = {} if past is None else past.layers[len(layers)]
                    slot = LayerCache(previous, 0 if past is None else past.length)
                x = block(x, phase, allowed, slot)
                if slot is not None:
                    layers.append(slot.current)
            return x

        stacks = self.transformer
        context = run(stacks.prelude, inputs_embeds * math.sqrt(self.config.n_embd))
        if input_states is None:
            state = self.initialize_state(context, generator=generator)
        else:
            if (input_states.shape != context.shape or input_states.device != context.device
                    or input_states.dtype != context.dtype):
                raise ValueError("Initial states must match the prelude output")
            state = input_states

        def core(latent, prompt):
            injected = stacks.adapter(torch.cat((latent, prompt), dim=-1))
            return run(stacks.core_block, injected)

        history = []
        for step in range(depth):
            if step < depth - live:
                with torch.no_grad():
                    state = core(state, context)
            elif self.config.gradient_checkpointing and self.training:
                # Checkpoint only the differentiable suffix, never cache writes.
                state = checkpoint(core, state, context, use_reentrant=False)
            else:
                state = core(state, context)
            if output_recurrent_states:
                history.append(state)

        latent = stacks.ln_f(state)
        hidden = stacks.ln_f(run(stacks.coda, latent))
        cache = None
        if use_cache:
            cache = HuginnCache(self.owner, visible.size(1), batch, tuple(layers),
                                visible.clone(), depth, revision)
        return HuginnOutput(hidden, latent, depth, live, cache, tuple(history))

    def forward(self, input_ids=None, **options):
        return self.inspect(input_ids, **options).last_hidden_state

    def save_safetensors(self, directory, *, max_shard_bytes=None):
        """Preserve both names of a tied output head as in Huginn-0125."""
        save_weights(self, directory, self.config.to_dict(), native=True, max_shard_bytes=max_shard_bytes)

    @classmethod
    def from_pretrained(cls, directory, *, device="cpu"):
        """Restore named local tensors without importing auxiliary Python files."""
        config = cls.config_class.from_pretrained(directory)
        weights = read_weights(checkpoint_files(directory))
        if config.tie_embeddings and "lm_head.weight" in weights and "transformer.wte.weight" in weights:
            if not torch.equal(weights["lm_head.weight"], weights["transformer.wte.weight"]):
                raise ValueError("Tied input and output tensors disagree")
        with torch.device("meta"):
            model = cls(config)
        model.load_state_dict(weights, strict=True, assign=True)
        if config.tie_embeddings and hasattr(model, "lm_head"):
            model.lm_head.weight = model.embedding.weight
        return model.to(device).eval()


class HuginnForCausalLM(GenerationMixin, HuginnModel):
    """Expose next-token training, segmented prefill and shared CoAI generation."""

    def __init__(self, config):
        super().__init__(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        if config.tie_embeddings:
            self.lm_head.weight = self.embedding.weight
        else:
            nn.init.normal_(self.lm_head.weight, std=config.initializer_range)

    @property
    def output(self):
        return self.lm_head

    def encode(self, input_ids=None, **options):
        return self.inspect(input_ids, **options).last_hidden_state

    def forward(self, input_ids=None, **options):
        return self.lm_head(self.encode(input_ids, **options)).float()

    def loss(
        self, input_ids, labels=None, *, attention_mask=None, backend="dense",
        token_chunk_size=256, vocab_chunk_size=4096, **options,
    ):
        """Shift unaligned labels once, skipping padding and ignored targets.

        For a sequence with internal padding the predicting token is the
        preceding visible one. A masked label still provides prompt context.
        """
        if backend not in ("dense", "tiled", "cuda"):
            raise ValueError("Expected dense, tiled or cuda loss")
        labels = input_ids.long() if labels is None else labels
        if labels.shape != input_ids.shape or labels.dtype != torch.long or labels.device != input_ids.device:
            raise ValueError("Expected int64 labels matching the prompt")
        hidden = self.encode(input_ids, attention_mask=attention_mask, **options)
        valid = torch.ones_like(labels, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        target_mask = valid & (labels != -100) & (valid.long().cumsum(1) > 1)
        if not target_mask.any():
            raise ValueError("No supervised target after shifting")
        rows, cols = target_mask.nonzero(as_tuple=True)
        indices = torch.arange(labels.size(1), device=labels.device).expand_as(labels)
        previous = indices.masked_fill(~valid, -1).cummax(1).values
        features = hidden[rows, previous[rows, cols - 1]]
        targets = labels[rows, cols]
        if ((targets < 0) | (targets >= self.config.vocab_size)).any():
            raise ValueError("Target outside vocabulary")
        if backend == "dense":
            return F.cross_entropy(self.lm_head(features).float(), targets)
        return linear_cross_entropy(
            features, self.lm_head.weight, targets, backend="cuda" if backend == "cuda" else "torch",
            token_chunk_size=token_chunk_size, vocab_chunk_size=vocab_chunk_size,
        )

    @torch.no_grad()
    def decode_hidden(self, tokens, cache=None, **options):
        result = self.inspect(tokens, past_key_values=cache, use_cache=True, **options)
        return result.last_hidden_state, result.past_key_values

    @torch.no_grad()
    def decode(self, tokens, cache=None, **options):
        hidden, updated = self.decode_hidden(tokens, cache, **options)
        return self.lm_head(hidden).float(), updated

    @torch.no_grad()
    def prefill(self, tokens, *, chunk_size=None, num_steps=None, attention_mask=None, input_states=None):
        """Score the final visible token, including rows with masked trailing chunks."""
        if tokens.ndim != 2 or not tokens.numel():
            raise ValueError("Expected nonempty prompts")
        if chunk_size is None:
            chunk_size = tokens.size(1)
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("Expected positive chunk size")
        if attention_mask is not None and attention_mask.shape != tokens.shape:
            raise ValueError("Mask and prompts must have equal shapes")
        if input_states is not None and input_states.shape != (*tokens.shape, self.config.n_embd):
            raise ValueError("Initial states must match all prompt columns")
        cache = final = None
        rows = torch.arange(tokens.size(0), device=tokens.device)
        for start in range(0, tokens.size(1), chunk_size):
            part = slice(start, start + chunk_size)
            hidden, cache = self.decode_hidden(
                tokens[:, part], cache, num_steps=num_steps,
                attention_mask=None if attention_mask is None else attention_mask[:, part],
                input_states=None if input_states is None else input_states[:, part],
            )
            mask = cache.mask[:, part]
            last = torch.arange(mask.size(1), device=tokens.device).masked_fill(~mask, -1).amax(1)
            candidate = hidden[rows, last.clamp_min(0)]
            final = candidate if final is None else torch.where((last >= 0)[:, None], candidate, final)
        if not cache.mask.any(1).all():
            raise ValueError("Every prompt needs at least one visible token")
        return self.lm_head(final).float(), cache

    def at_depth(self, num_steps):
        """Bind generation to a request-local depth without mutating the model."""
        self.config.visits(num_steps)
        return _DepthView(self, num_steps)

    def generate(self, tokens, *args, num_steps=None, **kwargs):
        depth = self.config.mean_recurrence if num_steps is None else num_steps
        return self.at_depth(depth).generate(tokens, *args, **kwargs)


class _DepthView(GenerationMixin):
    """Small generation adapter shared by cached, replay and beam decoding."""

    def __init__(self, model, steps):
        self.model = model
        self.config = model.config
        self.output = model.output
        self.steps = steps

    def encode(self, tokens):
        return self.model.encode(tokens, num_steps=self.steps)

    def decode_hidden(self, tokens, cache=None):
        return self.model.decode_hidden(tokens, cache, num_steps=self.steps)
