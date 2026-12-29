"""Moshi temporal and per-codebook decoders operating on discrete tokens.

https://arxiv.org/abs/2410.00037
https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/lm.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/moshi/modeling_moshi.py
"""

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ....cache_utils import DecoderCache
from ....generation.prefix.store import model_revision
from ....modeling_utils import PreTrainedModel
from .configuration_moshi import MoshiConfig


class MoshiModelOutput(NamedTuple):
    last_hidden_state: Tensor
    past_key_values: DecoderCache | None


class MoshiOutput(NamedTuple):
    logits: Tensor
    audio_logits: Tensor
    audio_mask: Tensor
    last_hidden_state: Tensor
    loss: Tensor | None
    text_loss: Tensor | None
    audio_loss: Tensor | None


class MoshiStreamState(NamedTuple):
    """Per-conversation snapshot. Histories are bounded by the maximum delay."""

    past_key_values: DecoderCache
    user_history: Tensor
    generated_history: Tensor
    revision: tuple

    @property
    def nbytes(self):
        """Count logical temporal KV and the two codec delay queues."""
        return self.past_key_values.nbytes + sum(
            t.numel() * t.element_size() for t in (self.user_history, self.generated_history)
        )

    def select(self, indices: Tensor):
        """Duplicate or reorder speakers without dropping delayed outputs."""
        cache = self.past_key_values.select(indices)
        rows = indices.to(self.user_history.device)
        return MoshiStreamState(cache, self.user_history.index_select(0, rows),
                                self.generated_history.index_select(0, rows), self.revision)


class MoshiChunk(NamedTuple):
    """Complete physical frames produced by an arbitrary input chunk."""

    first_frame: int
    text_ids: Tensor
    audio_codes: Tensor
    state: MoshiStreamState


class MoshiFrame(NamedTuple):
    """Aligned tokens are unavailable during warm-up. Logits follow the decoder clock."""

    text_ids: Tensor | None
    audio_codes: Tensor | None
    state: MoshiStreamState
    text_logits: Tensor
    audio_logits: Tensor


class _RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x):
        values = x.float()
        scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (values * scale * self.weight.float()).to(x.dtype)


class _Projection(nn.Module):
    """Temporal weights are shared. Depth weights vary along the codebook axis."""

    def __init__(self, inputs, outputs, config, depth):
        super().__init__()
        shape = (config.num_codebooks, outputs, inputs) if depth else (outputs, inputs)
        self.weight = nn.Parameter(torch.empty(shape))
        nn.init.normal_(self.weight, std=config.initializer_range)

    def forward(self, x, step=None):
        if self.weight.ndim == 2:
            return F.linear(x, self.weight)
        if step is not None:
            return F.linear(x, self.weight[step])
        return torch.einsum("bki,koi->bko", x, self.weight)


def _rotate(x, phases):
    cos, sin = phases
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class _Attention(nn.Module):
    def __init__(self, config, depth):
        super().__init__()
        width = config.depth_hidden_size if depth else config.hidden_size
        heads = config.depth_num_attention_heads if depth else config.num_attention_heads
        kv_heads = config.depth_num_key_value_heads if depth else config.num_key_value_heads
        self.head_dim = width // heads
        self.groups = heads // kv_heads
        self.q_proj = _Projection(width, width, config, depth)
        self.k_proj = _Projection(width, kv_heads * self.head_dim, config, depth)
        self.v_proj = _Projection(width, kv_heads * self.head_dim, config, depth)
        self.o_proj = _Projection(width, width, config, depth)

    def forward(self, x, mask, phases, past, step):
        def project(layer):
            return layer(x, step).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q, k, v = project(self.q_proj), project(self.k_proj), project(self.v_proj)
        if phases is not None:
            q, k = _rotate(q, phases), _rotate(k, phases)
        if past is not None:
            k = torch.cat((past["key"], k), dim=2)
            v = torch.cat((past["value"], v), dim=2)
        if self.groups > 1:
            keys = k.repeat_interleave(self.groups, dim=1)
            values = v.repeat_interleave(self.groups, dim=1)
        else:
            keys, values = k, v
        # Only a full depth pass needs the built-in upper-left causal mask.
        context = F.scaled_dot_product_attention(
            q, keys, values, attn_mask=mask, is_causal=mask is None and step is None,
        )
        return self.o_proj(context.transpose(1, 2).flatten(2), step), {"key": k, "value": v}


class _Layer(nn.Module):
    def __init__(self, config, depth=False):
        super().__init__()
        width = config.depth_hidden_size if depth else config.hidden_size
        ffn = config.depth_ffn_dim if depth else config.ffn_dim
        self.input_layernorm = _RMSNorm(width, config.rms_norm_eps)
        self.post_attention_layernorm = _RMSNorm(width, config.rms_norm_eps)
        self.self_attn = _Attention(config, depth)
        self.mlp = nn.ModuleDict({
            "fc1": _Projection(width, ffn, config, depth),
            "fc2": _Projection(ffn // 2, width, config, depth),
        })

    def forward(self, x, mask=None, phases=None, past=None, step=None):
        context, kv = self.self_attn(self.input_layernorm(x), mask, phases, past, step)
        x = x + context
        gate, up = self.mlp["fc1"](self.post_attention_layernorm(x), step).chunk(2, dim=-1)
        return x + self.mlp["fc2"](F.silu(gate) * up, step), kv


def _embedding(size, width, config):
    # One extra input row for the initial token. Output heads exclude it.
    table = nn.Embedding(size + 1, width)
    nn.init.normal_(table.weight, std=config.initializer_range)
    return table


def _check_tokens(name, ids, shape, device):
    if ids.shape != shape or ids.dtype not in (torch.int32, torch.long) or ids.device != device:
        raise ValueError(f"{name} must contain integer token IDs of shape {shape} on {device}")


class MoshiModel(PreTrainedModel):
    """Causal temporal transformer. Inputs here are already on the decoder clock."""

    config_class = MoshiConfig

    def __init__(self, config: MoshiConfig):
        super().__init__(config)
        self.embed_tokens = _embedding(config.vocab_size, config.hidden_size, config)
        self.audio_embeddings = nn.ModuleList(
            _embedding(config.audio_vocab_size, config.hidden_size, config)
            for _ in range(2 * config.num_codebooks)
        )
        self.layers = nn.ModuleList(_Layer(config) for _ in range(config.num_hidden_layers))
        self.norm = _RMSNorm(config.hidden_size, config.rms_norm_eps)
        self._cache_owner = object()

    def forward(
        self,
        input_ids: Tensor | None = None,
        user_audio_codes: Tensor | None = None,
        moshi_audio_codes: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        past_key_values: DecoderCache | None = None,
        use_cache: bool = False,
    ) -> MoshiModelOutput:
        cfg = self.config
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Pass exactly one of input_ids or inputs_embeds")
        if input_ids is not None:
            if input_ids.ndim != 2:
                raise ValueError("Expected input_ids [batch, frames]")
            inputs_embeds = self.embed_tokens(input_ids)
        if inputs_embeds.ndim != 3 or inputs_embeds.shape[-1] != cfg.hidden_size:
            raise ValueError("Expected inputs_embeds [batch, frames, hidden_size]")
        batch, frames, _ = inputs_embeds.shape
        if not batch or not frames:
            raise ValueError("Expected a nonempty batch and frame sequence")
        x = inputs_embeds
        if user_audio_codes is not None or moshi_audio_codes is not None:
            if user_audio_codes is None or moshi_audio_codes is None:
                raise ValueError("Both audio streams are required together")
            shape = (batch, cfg.num_codebooks, frames)
            _check_tokens("user_audio_codes", user_audio_codes, shape, x.device)
            _check_tokens("moshi_audio_codes", moshi_audio_codes, shape, x.device)
            codes = torch.cat((moshi_audio_codes, user_audio_codes), dim=1)
            x = sum(table(codes[:, i]) for i, table in enumerate(self.audio_embeddings)) + x

        past = past_key_values
        if past is not None and (past.owner is not self._cache_owner or past.batch_size != batch):
            raise ValueError("Cache belongs to a different model or batch")
        offset = 0 if past is None else past.length
        window = cfg.sliding_window
        retained = offset if window is None else min(offset, window)
        pos = torch.arange(offset, offset + frames, device=x.device)
        keys = torch.arange(offset - retained, offset + frames, device=x.device)
        distance = pos[:, None] - keys
        mask = distance >= 0
        if window is not None:
            mask &= distance < window

        # Rotary positions keep advancing after old keys leave the window.
        width = cfg.hidden_size // cfg.num_attention_heads
        exponent = torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width
        angles = pos.float()[:, None] / (cfg.rope_theta ** exponent)
        angles = torch.cat((angles, angles), dim=-1)
        phases = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        layers = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, mask, phases, None if past is None else past.layers[i])
            if use_cache:
                if window is not None and retained + frames > window:
                    kv = {name: value[:, :, -window:].clone() for name, value in kv.items()}
                layers.append(kv)
        cache = DecoderCache(self._cache_owner, offset + frames, batch, tuple(layers)) if use_cache else None
        return MoshiModelOutput(self.norm(x), cache)

def _sample(logits, temperature, generator):
    if temperature == 0:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


class MoshiDepthDecoder(PreTrainedModel):
    """Predict codebook k from the temporal state, current text and codes before k."""

    config_class = MoshiConfig

    def __init__(self, config: MoshiConfig):
        super().__init__(config)
        width = config.depth_hidden_size
        self.text_embed_tokens = _embedding(config.vocab_size, width, config)
        self.embed_tokens = nn.ModuleList(
            _embedding(config.audio_vocab_size, width, config) for _ in range(config.num_codebooks - 1)
        )
        self.input_projections = _Projection(config.hidden_size, width, config, depth=True)
        self.layers = nn.ModuleList(_Layer(config, depth=True) for _ in range(config.depth_num_hidden_layers))
        self.lm_heads = _Projection(width, config.audio_vocab_size, config, depth=True)

    def forward(self, input_ids: Tensor, last_hidden_state: Tensor) -> Tensor:
        """Teacher forcing over independent frames [N, K] with context [N, 1, H]."""
        n = last_hidden_state.shape[0]
        if last_hidden_state.shape != (n, 1, self.config.hidden_size):
            raise ValueError("Expected temporal context [frames, 1, hidden_size]")
        _check_tokens("depth input_ids", input_ids, (n, self.config.num_codebooks), last_hidden_state.device)
        embeddings = [self.text_embed_tokens(input_ids[:, 0])]
        embeddings.extend(table(input_ids[:, k + 1]) for k, table in enumerate(self.embed_tokens))
        x = torch.stack(embeddings, dim=1) + self.input_projections(last_hidden_state)
        for layer in self.layers:
            x, _ = layer(x)
        return self.lm_heads(x)

    def _generate(self, text, hidden, offset, temperature, generator):
        # Depth keys live for one tick only, even when temporal keys span many frames.
        past = [None] * len(self.layers)
        tokens, logits = [], []
        for k, delay in enumerate(self.config.codebook_delays):
            prev = self.text_embed_tokens(text) if k == 0 else self.embed_tokens[k - 1](tokens[-1])
            x = prev[:, None] + self.input_projections(hidden, k)
            for i, layer in enumerate(self.layers):
                x, past[i] = layer(x, past=past[i], step=k)
            logits.append(self.lm_heads(x[:, 0], k))
            if offset < delay:
                tokens.append(torch.full_like(text, self.config.audio_vocab_size))
            else:
                tokens.append(_sample(logits[-1], temperature, generator))
        return torch.stack(tokens, dim=1), torch.stack(logits, dim=1)


def _cross_entropy(logits, labels, mask=None):
    _check_tokens("labels", labels, logits.shape[:-1], logits.device)
    if mask is not None:
        labels = labels.masked_fill(~mask, -100)
    targets = labels.long().reshape(-1)
    total = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets, reduction="sum")
    return total / targets.ne(-100).sum().clamp_min(1)


class MoshiForConditionalGeneration(PreTrainedModel):
    """Train on simultaneous streams or generate from successive user codec frames."""

    config_class = MoshiConfig

    def __init__(self, config: MoshiConfig):
        super().__init__(config)
        self.model = MoshiModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        nn.init.normal_(self.lm_head.weight, std=config.initializer_range)
        self.depth_decoder = MoshiDepthDecoder(config)
        self.register_buffer("delays", torch.tensor(config.codebook_delays), persistent=False)

    def forward(
        self,
        input_ids: Tensor,
        user_audio_codes: Tensor,
        moshi_audio_codes: Tensor,
        *,
        text_labels: Tensor | None = None,
        audio_labels: Tensor | None = None,
    ) -> MoshiOutput:
        """Inputs and labels are in physical frame order. Labels only select loss targets."""
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("Expected nonempty input_ids [batch, frames]")
        cfg = self.config
        batch, frames = input_ids.shape
        shape = (batch, cfg.num_codebooks, frames)
        _check_tokens("input_ids", input_ids, input_ids.shape, self.delays.device)
        _check_tokens("user_audio_codes", user_audio_codes, shape, input_ids.device)
        _check_tokens("moshi_audio_codes", moshi_audio_codes, shape, input_ids.device)
        time = torch.arange(frames, device=input_ids.device)
        source = time - self.delays[:, None]

        def delayed(codes):
            gathered = codes.gather(2, source.clamp_min(0).expand_as(codes))
            return gathered.masked_fill(source < 0, cfg.audio_vocab_size)

        # Temporal inputs end one tick before the prediction. Depth starts
        # with *current* text and can see only earlier delayed codebooks.
        def previous(tokens, initial):
            return F.pad(tokens[..., :-1], (1, 0), value=initial)

        moshi = delayed(moshi_audio_codes)
        hidden = self.model(
            previous(input_ids, cfg.vocab_size),
            previous(delayed(user_audio_codes), cfg.audio_vocab_size),
            previous(moshi, cfg.audio_vocab_size),
        ).last_hidden_state
        logits = self.lm_head(hidden)
        depth_ids = torch.cat((input_ids[:, None], moshi[:, :-1]), dim=1)
        depth = self.depth_decoder(
            depth_ids.transpose(1, 2).reshape(-1, cfg.num_codebooks),
            hidden.reshape(-1, 1, cfg.hidden_size),
        )
        depth = depth.view(batch, frames, cfg.num_codebooks, cfg.audio_vocab_size).transpose(1, 2)
        # Undo delays without wrapping the unobserved tail to the start.
        ticks = time + self.delays[:, None]
        audio_mask = (ticks < frames).expand(shape)
        index = ticks.clamp_max(frames - 1)[..., None].expand_as(depth)
        audio_logits = depth.gather(2, index).masked_fill(~audio_mask[..., None], 0)

        text_loss = None if text_labels is None else _cross_entropy(logits, text_labels)
        audio_loss = None if audio_labels is None else _cross_entropy(audio_logits, audio_labels, audio_mask)
        loss = text_loss if audio_loss is None else audio_loss
        if text_loss is not None and audio_loss is not None:
            loss = text_loss + audio_loss
        return MoshiOutput(logits, audio_logits, audio_mask, hidden, loss, text_loss, audio_loss)

    @property
    def embedding(self):
        return self.model.embed_tokens

    def loss(self, input_ids: Tensor, user_audio_codes: Tensor, moshi_audio_codes: Tensor) -> Tensor:
        """Joint next-text and speech loss using all available targets."""
        return self(
            input_ids, user_audio_codes, moshi_audio_codes,
            text_labels=input_ids, audio_labels=moshi_audio_codes,
        ).loss

    @torch.no_grad()
    def generate_chunk(self, user_audio_codes: Tensor, state: MoshiStreamState | None = None,
                       **sampling) -> MoshiChunk:
        """Resume both streams and return only complete, aligned frames.

        Input shape is [batch, codebooks, ticks]. Framing is independent
        of chunk boundaries. Never flush with fake user audio. If generation
        stops during a delay, the last incomplete frames stay in the state.
        """
        if user_audio_codes.ndim != 3 or not user_audio_codes.numel():
            raise ValueError("Expected non-empty user_audio_codes [batch, codebooks, ticks]")
        cfg = self.config
        start = 0 if state is None else state.past_key_values.length
        first = max(0, start - max(cfg.codebook_delays))
        texts, speech = [], []
        for codes in user_audio_codes.unbind(-1):
            frame = self.generate_frame(codes, state, **sampling)
            state = frame.state
            if frame.text_ids is not None:
                texts.append(frame.text_ids)
                speech.append(frame.audio_codes)
        batch = user_audio_codes.size(0)
        text = torch.cat(texts, -1) if texts else user_audio_codes.new_empty((batch, 0), dtype=torch.long)
        audio = (torch.cat(speech, -1) if speech else
                 user_audio_codes.new_empty((batch, cfg.num_codebooks, 0), dtype=torch.long))
        return MoshiChunk(first, text, audio, state)

    @torch.no_grad()
    def generate_frame(
        self,
        user_audio_codes: Tensor,
        state: MoshiStreamState | None = None,
        *,
        text_temperature: float = 0.0,
        audio_temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> MoshiFrame:
        """Accept one [B, K] user frame. Emit frame t - max_delay once complete."""
        cfg = self.config
        if user_audio_codes.ndim == 3 and user_audio_codes.size(-1) == 1:
            user_audio_codes = user_audio_codes.squeeze(-1)
        batch = user_audio_codes.size(0)
        _check_tokens("user_audio_codes", user_audio_codes, (batch, cfg.num_codebooks), self.delays.device)
        if not batch or ((user_audio_codes < 0) | (user_audio_codes >= cfg.audio_vocab_size)).any():
            raise ValueError("Expected nonempty user_audio_codes in the codec vocabulary")
        revision = model_revision(self)
        if not all(0 <= t < math.inf for t in (text_temperature, audio_temperature)):
            raise ValueError("Temperatures must be finite and nonnegative")
        delay = max(cfg.codebook_delays)
        if state is None:
            user = user_audio_codes.new_full((batch, cfg.num_codebooks, delay + 1), cfg.audio_vocab_size)
            generated = torch.cat((user.new_full((batch, 1, delay + 1), cfg.vocab_size), user), dim=1)
            past = None
        else:
            past, user, generated, previous_revision = state
            if past.owner is not self.model._cache_owner or past.batch_size != batch:
                raise ValueError("Stream belongs to a different model or batch")
            if previous_revision != revision:
                raise ValueError("Stream refers to stale weights or a different precision")
            if (user.shape != (batch, cfg.num_codebooks, delay + 1)
                    or generated.shape != (batch, cfg.num_codebooks + 1, delay + 1)):
                raise ValueError("Invalid stream delay queues")
        offset = 0 if past is None else past.length
        # Read user[t - 1 - delay[k]] before enqueuing user[t].
        user_index = (delay - self.delays)[None, :, None].expand(batch, -1, 1)
        temporal = self.model(
            generated[:, 0, -1:], user.gather(2, user_index), generated[:, 1:, -1:],
            past_key_values=past, use_cache=True,
        )
        text_logits = self.lm_head(temporal.last_hidden_state[:, 0])
        text = _sample(text_logits, text_temperature, generator)
        codes, audio_logits = self.depth_decoder._generate(
            text, temporal.last_hidden_state, offset, audio_temperature, generator,
        )
        user = torch.cat((user[..., 1:], user_audio_codes[..., None]), dim=2)
        next_tokens = torch.cat((text[:, None], codes), dim=1)
        generated = torch.cat((generated[..., 1:], next_tokens[..., None]), dim=2)
        state = MoshiStreamState(temporal.past_key_values, user, generated, revision)
        if offset < delay:
            return MoshiFrame(None, None, state, text_logits, audio_logits)
        audio = generated[:, 1:].gather(2, self.delays[None, :, None].expand(batch, -1, 1))
        return MoshiFrame(generated[:, 0, :1].clone(), audio, state, text_logits, audio_logits)
