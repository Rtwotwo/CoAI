"""Batched beam search with parent-indexed KV cache reordering."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .autoregressive import AutoregressiveDecoder
from .configuration_utils import GenerationConfig
from .logits_process import process_logits
from .stopping_criteria import should_stop, update_finished


@dataclass(frozen=True)
class BeamSearchOutput:
    """Ranked sequences [batch, beams, time] and aligned scores and lengths.

    Lengths exclude prompt tokens and include the first EOS. Completed
    hypotheses repeat EOS in rectangular storage, without extra likelihood
    or length. Scores are cumulative log probabilities divided by the
    generated length raised to the requested penalty.
    """

    sequences: Tensor
    scores: Tensor
    lengths: Tensor


@torch.no_grad()
def beam_search(
    model, tokens: Tensor, max_new_tokens: int, *, num_beams: int = 4,
    length_penalty: float = 1.0, eos_token_id: int | None = None, use_cache: bool = True,
    min_new_tokens: int = 0, repetition_penalty: float = 1.0,
) -> BeamSearchOutput:
    """Keep the best B continuations per prompt at each expansion.

    All candidates compete by accumulated log probability during pruning.
    Length normalization is applied only for the final ordering. A finished
    path retains a slot only while it remains among the top B hypotheses.
    This search is deterministic given deterministic model scores.
    """
    vocab = model.config.vocab_size
    config = GenerationConfig(
        max_new_tokens=max_new_tokens, num_beams=num_beams, length_penalty=length_penalty,
        eos_token_id=eos_token_id, use_cache=use_cache, min_new_tokens=min_new_tokens,
        repetition_penalty=repetition_penalty,
    ).resolve(vocab)
    if max_new_tokens < 1:
        raise ValueError("Beam search requires a positive generation horizon")
    decoder = AutoregressiveDecoder(model, use_cache=use_cache)
    state = decoder.prefill(tokens)
    batch = tokens.size(0)
    scores = state.logits.new_zeros(batch, 1, dtype=torch.float32)
    lengths = torch.zeros_like(scores, dtype=torch.long)
    finished = torch.zeros_like(scores, dtype=torch.bool)
    offsets = torch.arange(batch, device=tokens.device)[:, None]
    for step in range(max_new_tokens):
        width = scores.size(1)
        processed = process_logits(state.tokens, state.logits, step, config)
        log_probs = processed.log_softmax(-1).reshape(batch, width, vocab)
        if eos_token_id is not None:
            log_probs.masked_fill_(finished.unsqueeze(-1), -torch.inf)
            log_probs[..., eos_token_id].masked_fill_(finished, 0)
        candidates = scores.unsqueeze(-1) + log_probs
        scores, indices = candidates.flatten(1).topk(num_beams, dim=1)
        parent = indices // vocab
        selected = indices % vocab
        # Flattening uses the old width. The first expansion has only one
        # parent per prompt, even if the requested beam width is much larger.
        rows = (parent + offsets * width).flatten()
        done = finished.gather(1, parent)
        lengths = lengths.gather(1, parent) + (~done).long()
        finished = update_finished(done, selected, eos_token_id)
        suffix = selected.reshape(-1, 1)
        if should_stop(step, max_new_tokens, finished, eos_token_id):
            sequences = torch.cat((state.tokens.index_select(0, rows), suffix), dim=1)
            break
        state = decoder.append(state.select(rows), suffix)
    normalized = scores / lengths.float().pow(length_penalty)
    ranked, order = normalized.sort(dim=1, descending=True)
    sequences = sequences.reshape(batch, num_beams, -1)
    sequences = sequences.gather(1, order.unsqueeze(-1).expand_as(sequences))
    return BeamSearchOutput(sequences, ranked, lengths.gather(1, order))
