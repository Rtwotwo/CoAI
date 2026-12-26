"""Replay a Huginn trajectory at multiple depths under identical latent noise.

The recurrence follows https://arxiv.org/abs/2502.05171. The comparison
exercises every physical cache entry at each logical depth, including
the prelude and coda. Logical KV bytes exclude visibility metadata.
"""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from ..models.language.huginn import HuginnForCausalLM


@dataclass(frozen=True)
class DepthReplay:
    """One fixed-depth run of a teacher-forced unpadded sequence."""

    steps: int
    visits: int
    kv_bytes: int
    max_logit_error: float
    max_key_error: float
    max_value_error: float
    max_latent_error: float
    relative_update: float
    next_token_nll: float


def _check(left, right, name, atol, rtol):
    torch.testing.assert_close(left, right, rtol=rtol, atol=atol, msg=lambda msg: f"{name}: {msg}")
    return float((left.float() - right.float()).abs().amax())


@torch.no_grad()
def replay_huginn(
    model: HuginnForCausalLM, tokens: torch.Tensor, *, depths=(1, 2, 4), chunk_size=3,
    seed=0, atol=2e-5, rtol=2e-5,
) -> tuple[DepthReplay, ...]:
    """Compare complete and segmented passes at a common random initialization.

    Run on an evaluation model. This function never switches mode or seeds
    the global RNG. It intentionally materializes the full reference logits
    and both sets of KV tensors, so use short sequences for first checks.
    Specify tolerances explicitly when comparing reduced-precision kernels.
    """
    depths = tuple(depths)
    if model.training or tokens.ndim != 2 or tokens.size(1) < 2 or not tokens.size(0):
        raise ValueError("Use an evaluation model and at least two tokens per row")
    if not depths or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Provide depths and a positive chunk size")
    for depth in depths:
        model.config.visits(depth)
    generator = torch.Generator(device=tokens.device).manual_seed(seed)
    noise = model.initialize_state(model.embedding(tokens), generator=generator)
    results = []
    for depth in depths:
        oracle = model.inspect(tokens, input_states=noise, num_steps=depth, use_cache=True,
                               output_recurrent_states=True)
        full = model.output(oracle.last_hidden_state).float()
        reference = oracle.past_key_values
        cache = None
        logits_error = state_error = 0.
        for start in range(0, tokens.size(1), chunk_size):
            span = slice(start, start + chunk_size)
            part = model.inspect(tokens[:, span], input_states=noise[:, span], num_steps=depth,
                                 use_cache=True, past_key_values=cache, output_recurrent_states=True)
            cache = part.past_key_values
            prefix = f"depth {depth}, column {start}"
            logits_error = max(logits_error, _check(
                model.output(part.last_hidden_state).float(), full[:, span], prefix + " logits", atol, rtol,
            ))
            for step, actual in enumerate(part.recurrent_states):
                state_error = max(state_error, _check(
                    actual, oracle.recurrent_states[step][:, span], f"{prefix}, step {step}", atol, rtol,
                ))
        expected = model.config.visits(depth)
        if len(cache.layers) != expected or len(reference.layers) != expected:
            raise AssertionError(f"Expected {expected} logical layers")
        errors = {"key": 0., "value": 0.}
        for i, (actual, target) in enumerate(zip(cache.layers, reference.layers)):
            for field in errors:
                errors[field] = max(errors[field], _check(
                    actual[field], target[field], f"depth {depth}, visit {i}, {field}", atol, rtol,
                ))
        prior = oracle.recurrent_states[-2] if depth > 1 else noise
        delta = (oracle.recurrent_states[-1].float() - prior.float()).norm()
        relative = delta / oracle.recurrent_states[-1].float().norm().clamp_min(1e-12)
        nll = F.cross_entropy(full[:, :-1].flatten(0, 1), tokens[:, 1:].long().reshape(-1))
        results.append(DepthReplay(depth, expected, cache.nbytes, logits_error, errors["key"],
                                   errors["value"], state_error, float(relative), float(nll)))
        del oracle, reference, cache, full, part
    return tuple(results)
