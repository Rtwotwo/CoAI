"""Feedback-conditioned distillation on multimodal student responses.

SDPO derives token credit from a feedback-conditioned self-teacher.
https://arxiv.org/abs/2601.20802
https://github.com/lasgroup/SDPO

This CoAI adapter aligns separately packed student and teacher prompts.
It handles processor labels, different visual prefix widths, LoopVL answer
visibility and the restricted action support of image-to-text generation.
Feedback construction and reward verification belong to the caller.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .objectives import DistillationResult
from .sdpo import sdpo_loss
from .trainer import _scoring


def _support(model):
    cfg = model.config
    if cfg.model_type not in ("gemma3", "loopvl", "qwen3_vl", "qwen2_5_vl", "idefics3"):
        raise ValueError("Use Gemma 3, LoopVL, Idefics3, Qwen2.5-VL or Qwen3-VL for multimodal SDPO")
    # generate() excludes media IDs. A sentinel beyond the embedding table
    # is already absent from the output distribution and needs no removal.
    return cfg.vocab_size, tuple(sorted(i for i in cfg.media_ids if 0 <= i < cfg.vocab_size))


@torch.no_grad()
def sample_multimodal_answers(
    model, prompt, *, max_new_tokens: int, temperature: float = 1., generator=None,
    prefix_cache=None, namespace: str | None = None,
) -> list[list[int]]:
    """Sample an untruncated policy and retain the first EOS, never EOS padding.

    Pass the returned lists to both processors via answers=. Text sampling
    uses the same temperature as the loss. Reuse is optional for collection
    only. The subsequent student pass must build a fresh autograd graph.
    """
    _support(model)
    if type(max_new_tokens) is not int or max_new_tokens < 1 or not 0 < temperature < math.inf:
        raise ValueError("Use a positive rollout length and finite positive temperature")
    if "labels" in prompt:
        raise ValueError("Sampling prompts must not contain answer labels")
    if prefix_cache is None and namespace is not None:
        raise ValueError("A namespace requires a prefix cache")
    output = model.generate(
        **prompt, max_new_tokens=max_new_tokens, temperature=temperature,
        generator=generator, prefix_cache=prefix_cache, namespace=namespace,
    )
    eos = model.config.text_config.eos_token_id
    stops = set(eos) if isinstance(eos, (tuple, list)) else {eos}
    answers = []
    for row in output[:, prompt["input_ids"].size(1):].tolist():
        end = next((i + 1 for i, token in enumerate(row) if token in stops), len(row))
        answers.append(row[:end])
    return answers


@dataclass(frozen=True)
class _Response:
    tokens: Tensor
    valid: Tensor
    previous: Tensor


def _positions(model, batch, support):
    """Validate a left-padded processor batch and gather predecessor columns."""
    ids = batch.get("input_ids")
    valid = batch.get("attention_mask")
    labels = batch.get("labels")
    if (not isinstance(ids, Tensor) or ids.ndim != 2 or ids.dtype != torch.long or not ids.numel()
            or not isinstance(valid, Tensor) or valid.shape != ids.shape or valid.device != ids.device
            or not isinstance(labels, Tensor) or labels.shape != ids.shape or labels.dtype != torch.long
            or labels.device != ids.device or ids.device != model.embedding.weight.device):
        raise ValueError("Expected aligned processor IDs, attention masks and int64 answer labels")
    if not ((valid == 0) | (valid == 1)).all() or (valid[:, 1:].bool() < valid[:, :-1].bool()).any():
        raise ValueError("Use left-padded prompts with no interior gaps")
    active = labels.ne(-100)
    lengths = active.sum(1)
    if (lengths < 1).any() or (lengths >= valid.long().sum(1)).any():
        raise ValueError("Every response needs a nonempty visible prompt and answer")
    if (active[:, :-1] & ~active[:, 1:]).any() or not torch.equal(labels[active], ids[active]):
        raise ValueError("Answer labels must be an unshifted contiguous suffix of the input")
    if model.config.model_type == "loopvl":
        # A missing split would let teacher-forced responses leak into
        # the recurrent bidirectional prompt and its instruction pooling.
        types = batch.get("token_type_ids")
        if not isinstance(types, Tensor) or not torch.equal(types, active):
            raise ValueError("LoopVL token types must separate exactly the answer suffix")
    size, excluded = support
    target = labels[active]
    if (target < 0).any() or (target >= size).any() or any((target == i).any() for i in excluded):
        raise ValueError("Response targets must lie in the generated text vocabulary")
    logical = torch.arange(int(lengths.max()), device=ids.device)
    mask = logical < lengths[:, None]
    columns = (ids.size(1) - lengths[:, None] + logical).masked_fill(~mask, 1)
    tokens = ids.gather(1, columns).masked_fill(~mask, 0)
    return _Response(tokens, mask, columns - 1)


def _scores(model, batch, response, columns):
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    if any(k in inputs for k in ("past_key_values", "use_cache", "image_features", "projected",
                                 "video_features", "image_hidden_states", "prefix_cache")):
        raise ValueError("Use uncached processor inputs for the differentiable replay")
    backbone = model if model.config.model_type == "loopvl" else model.model
    hidden = backbone.inspect(**inputs).last_hidden_state
    rows = torch.arange(len(hidden), device=hidden.device)
    # Avoid a full [batch, prompt + response, vocabulary] allocation.
    selected = hidden[rows[:, None], response.previous]
    logits = model.lm_head(selected)
    return logits if columns is None else logits.index_select(-1, columns)


def multimodal_sdpo_loss(
    model, student_batch, feedback_batch, *, teacher=None, method="reverse_kl",
    temperature=1., chunk_size=128, top_k=None, include_rows: Tensor | None = None,
) -> DistillationResult:
    """Distill the same answer under ordinary and feedback-augmented contexts.

    Supply raw model-specific processor outputs with answers= on both
    sides. The teacher can be a frozen moving copy. By default it shares
    the student's weights under no_grad. Only rows selected by include_rows
    participate in the objective. Returned diagnostics are in response
    order with zero values after each answer. Use the same tokenizer,
    model family and sampling temperature on both sides.
    """
    teacher = model if teacher is None else teacher
    support = _support(model)
    if (teacher.config.model_type != model.config.model_type or _support(teacher) != support
            or teacher.embedding.weight.device != model.embedding.weight.device):
        raise ValueError("Teacher and student must share family, vocabulary and device")
    student = _positions(model, student_batch, support)
    target = _positions(teacher, feedback_batch, support)
    if not torch.equal(student.valid, target.valid) or not torch.equal(student.tokens, target.tokens):
        raise ValueError("Both contexts must score the same sampled answer per row")
    valid = student.valid
    if include_rows is not None:
        if (not isinstance(include_rows, Tensor) or include_rows.shape != (len(valid),)
                or include_rows.device != valid.device or include_rows.dtype != torch.bool):
            raise ValueError("Use an aligned boolean feedback selection mask")
        valid = valid & include_rows[:, None]
    size, blocked = support
    tokens, columns = student.tokens, None
    if blocked:
        # Removing classes avoids undefined KL terms from two -inf scores.
        keep = torch.ones(size, dtype=torch.bool, device=valid.device)
        keep[list(blocked)] = False
        columns = keep.nonzero(as_tuple=True)[0]
        tokens = (keep.long().cumsum(0) - 1)[tokens]
    with _scoring(model, teacher):
        with torch.no_grad():
            reference = _scores(teacher, feedback_batch, target, columns)
        policy = _scores(model, student_batch, student, columns)
    return sdpo_loss(policy, reference, tokens, valid, method=method, temperature=temperature,
                     chunk_size=chunk_size, top_k=top_k)
