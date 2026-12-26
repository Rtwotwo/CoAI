"""Numerical replay of two simultaneous codec streams on the Moshi decoder clock.

https://arxiv.org/abs/2410.00037
https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/lm.py
"""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from ..models.audio_language.moshi import MoshiForConditionalGeneration


@dataclass(frozen=True)
class DuplexReplay:
    """Maximum absolute logit differences and temporal KV growth per chunk."""

    interrupt_at: int
    first_response_tick: int
    audio_targets: int
    cache_lengths: tuple[int, ...]
    retained_frames: tuple[int, ...]
    kv_bytes: tuple[int, ...]
    max_text_error: float
    max_audio_error: float
    max_prefix_error: float
    text_delta: float
    audio_delta: float


def _schedule(codes, config):
    # Column zero primes the temporal decoder. Column t+1 belongs to tick t.
    frames = codes.size(-1)
    clock = codes.new_full((*codes.shape[:2], frames + 1), config.audio_vocab_size)
    for k, delay in enumerate(config.codebook_delays):
        if delay < frames:
            clock[:, k, delay + 1:] = codes[:, k, :frames - delay]
    return clock


def _stream(model, text, user, assistant, chunk_size):
    config = model.config
    batch, frames = text.shape
    text = F.pad(text, (1, 0), value=config.vocab_size)
    user = _schedule(user, config)
    assistant = _schedule(assistant, config)
    cache = None
    text_logits, audio_logits, growth = [], [], []
    for start in range(0, frames, chunk_size):
        end = min(start + chunk_size, frames)
        span = slice(start, end)
        out = model.model(
            text[:, span], user[..., span], assistant[..., span], past_key_values=cache, use_cache=True,
        )
        cache = out.past_key_values
        retained = min(end, config.sliding_window or end)
        if cache is None or cache.length != end or len(cache.layers) != config.num_hidden_layers:
            raise AssertionError(f"Invalid temporal cache after {end} ticks")
        shape = (batch, config.num_key_value_heads, retained, config.hidden_size // config.num_attention_heads)
        for i, layer in enumerate(cache.layers):
            if any(layer[key].shape != shape for key in ("key", "value")):
                raise AssertionError(f"Layer {i} should retain {retained} frames after {end} ticks")
        growth.append((cache.length, retained, cache.nbytes))

        # Depth consumes current text and the earlier codebooks at this tick.
        current = slice(start + 1, end + 1)
        ids = torch.cat((text[:, None, current], assistant[:, :-1, current]), dim=1)
        hidden = out.last_hidden_state
        text_logits.append(model.lm_head(hidden))
        depth = model.depth_decoder(ids.transpose(1, 2).flatten(0, 1), hidden.flatten(0, 1)[:, None])
        audio_logits.append(depth.unflatten(0, (batch, end - start)))

    return torch.cat(text_logits, 1), torch.cat(audio_logits, 1).transpose(1, 2), growth


@torch.no_grad()
def replay_duplex(
    model: MoshiForConditionalGeneration,
    input_ids: torch.Tensor,
    user_audio_codes: torch.Tensor,
    moshi_audio_codes: torch.Tensor,
    *,
    chunk_size: int = 3,
    interrupt_at: int | None = None,
    atol: float = 2e-5,
    rtol: float = 2e-5,
) -> DuplexReplay:
    """Replay unpadded text [B,T] and two physical codec tracks [B,K,T].

    Compare cached chunks with full teacher forcing on both the original
    and interrupted tracks. Change user codes starting at interrupt_at
    (default near the midpoint), keeping assistant codes and text fixed.
    Use short sequences on an evaluation model. No sampling or mode changes.
    """
    if model.training or input_ids.ndim != 2 or not input_ids.numel():
        raise ValueError("Expected an evaluation model and nonempty input_ids [batch, frames]")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    config = model.config
    frames = input_ids.size(1)
    earliest = min(config.codebook_delays)
    if interrupt_at is None:
        interrupt_at = min(frames // 2, frames - earliest - 2)
    if type(interrupt_at) is not int or not 0 <= interrupt_at < frames - earliest - 1:
        raise ValueError("interrupt_at must leave time for at least one response tick")
    if config.audio_vocab_size < 2:
        raise ValueError("An interruption requires at least two audio codes")
    for ids, size in ((input_ids, config.vocab_size), (user_audio_codes, config.audio_vocab_size),
                      (moshi_audio_codes, config.audio_vocab_size)):
        if ((ids < 0) | (ids >= size)).any():
            raise ValueError("Replay requires in-vocabulary IDs without padding or start tokens")

    first = interrupt_at + earliest + 1
    delays = input_ids.new_tensor(config.codebook_delays, dtype=torch.long)[:, None]
    times = torch.arange(frames, device=input_ids.device)
    # Both masks select the same (book, physical frame) pairs in book-major order.
    ticks = times + delays
    valid = ticks < frames
    ready = times >= delays

    def check(actual, expected, name):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol, msg=lambda msg: f"{name}: {msg}")
        error = float((actual - expected).abs().amax())
        if not math.isfinite(error):
            raise AssertionError(f"{name}: nonfinite logits")
        return error

    def run(user):
        full = model(input_ids, user, moshi_audio_codes)
        torch.testing.assert_close(full.audio_mask, valid.expand_as(moshi_audio_codes))
        text, audio, growth = _stream(model, input_ids, user, moshi_audio_codes, chunk_size)
        return (full.logits, full.audio_logits[:, valid]), (text, audio[:, ready]), growth

    full, cached, growth = run(user_audio_codes)
    changed = user_audio_codes.clone()
    changed[..., interrupt_at:] = (changed[..., interrupt_at:] + 1) % config.audio_vocab_size
    other_full, other_cached, other_growth = run(changed)
    if growth != other_growth:
        raise AssertionError("Changing user codes changed temporal cache growth")

    text_errors, audio_errors = [], []
    for name, expected, actual in (("original", full, cached), ("interrupted", other_full, other_cached)):
        text_errors.append(check(actual[0], expected[0], f"{name} text replay"))
        audio_errors.append(check(actual[1], expected[1], f"{name} audio replay"))

    # A delayed book can react at a physical frame preceding the interruption.
    prefix = ticks[valid] < first
    prefix_errors = []
    for name, before, after in (("full", full, other_full), ("cached", cached, other_cached)):
        prefix_errors.append(check(after[0][:, :first], before[0][:, :first], f"{name} pre-interruption text"))
        prefix_errors.append(check(after[1][:, prefix], before[1][:, prefix], f"{name} pre-interruption audio"))

    text, audio = full
    other_text, other_audio = other_full
    return DuplexReplay(
        interrupt_at=interrupt_at,
        first_response_tick=first,
        audio_targets=audio.size(0) * audio.size(1),
        cache_lengths=tuple(row[0] for row in growth),
        retained_frames=tuple(row[1] for row in growth),
        kv_bytes=tuple(row[2] for row in growth),
        max_text_error=max(text_errors),
        max_audio_error=max(audio_errors),
        max_prefix_error=max(prefix_errors),
        text_delta=float((other_text[:, first:] - text[:, first:]).abs().amax()),
        audio_delta=float((other_audio[:, ~prefix] - audio[:, ~prefix]).abs().amax()),
    )
