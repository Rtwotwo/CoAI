"""Draft-and-verify sampling for two causal models with a shared vocabulary.

Algorithm 1 of Leviathan, Kalman and Matias, Fast Inference from Transformers
via Speculative Decoding, https://arxiv.org/abs/2211.17192
See also Chen et al., Accelerating Large Language Model Decoding with
Speculative Sampling, https://arxiv.org/abs/2302.01318

The target and draft must assign the same meaning to each token ID.
Vocabulary sizes can be checked locally, tokenizer semantics cannot.
Every batch row owns a separate pair of snapshots and an independent
stopping boundary. This reference implementation serializes the rows.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .autoregressive import AutoregressiveDecoder


@dataclass(frozen=True)
class SpeculativeOutput:
    """Padded sequences and per-row accounting on the prompt device.

    lengths includes the prompt and any generated EOS. proposed counts
    all draft tokens, including unused ones after a rejection. accepted
    excludes target corrections and bonus draws. target_calls includes
    snapshot repair passes as well as verification passes.
    """

    sequences: Tensor
    lengths: Tensor
    proposed: Tensor
    accepted: Tensor
    corrections: Tensor
    target_calls: Tensor

    @property
    def acceptance_rate(self) -> float:
        return int(self.accepted.sum()) / max(1, int(self.proposed.sum()))


def _distribution(logits: Tensor, temperature: float) -> Tensor:
    """Compute a stable categorical distribution or a greedy point mass."""
    if temperature == 0:
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(-1, logits.argmax(-1, True), 1.)
    x = logits.double() if logits.dtype == torch.float64 else logits.float()
    return ((x - x.amax(-1, keepdim=True)) / temperature).softmax(-1)


def _draw(probabilities: Tensor, greedy: bool, generator) -> Tensor:
    if greedy:
        return probabilities.argmax(-1, keepdim=True)
    return torch.multinomial(probabilities, 1, generator=generator)


def _correction(p: Tensor, q: Tensor) -> Tensor:
    """Conditional law of a replacement after a rejected proposal.

    Accepted mass at each vocabulary item equals min(p, q). The remaining
    target mass is exactly the positive part of p - q. An empty residual
    means the caller tried to repair a mathematically impossible rejection.
    """
    residual = (p.double() - q.double()).clamp_min_(0)
    mass = residual.sum(-1, keepdim=True)
    if not torch.isfinite(mass).all() or (mass <= 0).any():
        raise FloatingPointError("Rejected proposal has no positive residual mass")
    return residual / mass


def _verify(
    tokens: Tensor, target: Tensor, draft: Tensor, greedy: bool,
    generator: torch.Generator | None,
) -> tuple[int, Tensor | None]:
    """Return the accepted prefix length and at most one correction.

    target and draft are [k, vocab] distributions conditioned on the same
    successive prefixes. Compute all tests together and ignore decisions
    after the first failure. Tests compare u*q to p without dividing by
    a small proposal probability. No RNG is consumed in greedy mode.
    """
    p = target.gather(1, tokens[:, None]).squeeze(1)
    q = draft.gather(1, tokens[:, None]).squeeze(1)
    if greedy:
        rejected = p == 0
    else:
        u = torch.rand(p.shape, dtype=p.dtype, device=p.device, generator=generator)
        rejected = (p < q) & (u * q >= p)
    bad = rejected.nonzero(as_tuple=True)[0]
    if not bad.numel():
        return tokens.numel(), None
    index = int(bad[0])
    probabilities = _correction(target[index], draft[index])
    replacement = _draw(probabilities, greedy, generator).reshape(1, 1)
    return index, replacement


def _generate_row(
    target, draft, prompt: Tensor, budget: int, window: int, temperature: float,
    eos: int | None, use_cache: bool, generator: torch.Generator | None,
    fallback_after: int | None,
) -> tuple[Tensor, int, int, int, int]:
    """Verify a block and carry its final committed token to the next pass.

    At each iteration the target snapshot covers the committed prefix
    except for pending. Feed pending together with all speculative tokens.
    If every proposal is accepted, the resulting snapshot is already valid
    for the next iteration. A rejection repairs the snapshot by replaying
    only known-good tokens from the prefix saved before verification.
    """
    greedy = temperature == 0
    decoder = AutoregressiveDecoder(draft, use_cache=use_cache)
    prefix = decoder.prefill(prompt) if budget > 1 else None
    tokens, pending, cache = prompt, prompt, None
    proposed = accepted = corrections = calls = 0
    drafting, misses = True, 0
    while budget:
        # Reserve one position for a target token. This also avoids asking
        # a finite positional table to encode the final generated token.
        count = min(window, budget - 1) if drafting else 0
        branch = prefix
        proposals, distributions = [], []
        for step in range(count):
            if not torch.isfinite(branch.logits).all():
                raise FloatingPointError("Nonfinite draft logits")
            q = _distribution(branch.logits, temperature)
            candidate = _draw(q, greedy, generator)
            distributions.append(q)
            proposals.append(candidate)
            if eos is not None and candidate.item() == eos:
                break
            if step + 1 < count:
                branch = decoder.append(branch, candidate)

        block = torch.cat(proposals, dim=1) if proposals else tokens[:, :0]
        k = block.size(1)
        proposed += k
        if use_cache:
            inputs = torch.cat((pending, block), 1)
            hidden, verified_cache = target.decode_hidden(inputs, cache)
        else:
            hidden = target.encode(torch.cat((tokens, block), 1))
        calls += 1
        # Position immediately preceding candidate zero scores that token.
        # The last position provides the bonus distribution on acceptance.
        scores = target.output(hidden[:, -(k + 1):])[0]
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite target logits")
        p = _distribution(scores, temperature)
        matched, correction = k, None
        if k:
            matched, correction = _verify(
                block[0], p[:k], torch.cat(distributions), greedy, generator,
            )
        accepted += matched
        good = block[:, :matched]
        if correction is None and k and eos is not None and good[0, -1].item() == eos:
            tokens = torch.cat((tokens, good), 1)
            break
        if correction is None:
            final = _draw(p[-1:], greedy, generator)
        else:
            corrections += 1
            final = correction
        committed = torch.cat((good, final), 1)
        tokens = torch.cat((tokens, committed), 1)
        budget -= committed.size(1)
        if not budget or (eos is not None and final.item() == eos):
            break

        # CoAI scheduling policy. A run of zero-acceptance blocks can
        # indicate a poor draft. Switching the remaining suffix to ordinary
        # target draws preserves the conditional distribution at this prefix.
        misses = misses + 1 if correction is not None and not matched else 0
        if fallback_after is not None and misses >= fallback_after:
            drafting = False
            prefix = None
        if use_cache:
            if correction is None:
                cache, pending = verified_cache, final
            elif not drafting or budget == 1 or pending.size(1) + committed.size(1) <= window:
                # Fuse short repairs into the next verification pass. Bound
                # pending work during repeated rejections. A final ordinary
                # decode can consume any remaining tail in a single pass.
                pending = torch.cat((pending, committed), 1)
            else:
                # Sliding windows may evict the prefix. Recurrent memories
                # cannot roll back by slicing. Replay from a clean snapshot.
                _, cache = target.decode_hidden(torch.cat((pending, good), 1), cache)
                calls += 1
                pending = final
        if drafting and budget > 1:
            if correction is None:
                # The draft branch consumed all proposals except the last.
                prefix = decoder.append(branch, committed[:, -2:])
            else:
                prefix = decoder.append(prefix, committed)
    return tokens[0], proposed, accepted, corrections, calls


@torch.no_grad()
def speculative_generate(
    target, draft, prompts: Tensor, max_new_tokens: int, *, draft_tokens: int = 4,
    temperature: float = 0., eos_token_id: int | None = None, pad_token_id: int = 0,
    use_cache: bool = True, generator: torch.Generator | None = None,
    fallback_after: int | None = 2,
) -> SpeculativeOutput:
    """Generate with greedy verification or exact categorical rejection sampling.

    Both models implement the CoAI encode, decode_hidden and output contract.
    Prompts are nonempty unpadded integer rows. EOS is active only in generated
    content. Set use_cache=False for an independent full-prefix baseline.
    Positive temperature applies to both models and preserves the corresponding
    target distribution. Identical seeds need not match ordinary sampling,
    because draft draws and acceptance decisions consume random numbers.
    After fallback_after consecutive blocks fail at their first proposal,
    finish that row with the target alone. Set None for fixed speculation.
    """
    if fallback_after is not None and (type(fallback_after) is not int or fallback_after < 1):
        raise ValueError("fallback_after must be a positive integer or None")
    if type(max_new_tokens) is not int or max_new_tokens < 0 or type(draft_tokens) is not int or draft_tokens < 1:
        raise ValueError("Use a nonnegative generation length and a positive draft length")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("Use a finite nonnegative temperature")
    if prompts.ndim != 2 or not prompts.numel() or prompts.dtype not in (torch.long, torch.int32):
        raise ValueError("Provide nonempty integer prompt rows")
    vocab = target.config.vocab_size
    if draft.config.vocab_size != vocab:
        raise ValueError("Both models must use the same vocabulary")
    boundaries = (pad_token_id,) if eos_token_id is None else (pad_token_id, eos_token_id)
    if any(type(t) is not int or not 0 <= t < vocab for t in boundaries):
        raise ValueError("Special tokens must be valid vocabulary IDs")
    if (prompts < 0).any() or (prompts >= vocab).any():
        raise ValueError("Prompt tokens must be valid vocabulary IDs")
    modes = {part: part.training for model in (target, draft) for part in model.modules()}
    try:
        target.eval()
        draft.eval()
        rows = [
            _generate_row(target, draft, row, max_new_tokens, draft_tokens, temperature,
                          eos_token_id, use_cache, generator, fallback_after)
            for row in prompts.long().split(1)
        ]
    finally:
        for part, training in modes.items():
            part.training = training

    sequences = torch.nn.utils.rnn.pad_sequence(
        [r[0] for r in rows], batch_first=True, padding_value=pad_token_id,
    )
    metrics = torch.tensor(
        [(row[0].numel(), *row[1:]) for row in rows], device=prompts.device, dtype=torch.long,
    )
    return SpeculativeOutput(sequences, *metrics.unbind(1))
