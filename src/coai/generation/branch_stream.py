"""Generate one or more text responses from a shared multimodal context.

Siblings read a common prefix and only project new private tokens. Prompt
decomposition follows https://arxiv.org/abs/2402.05099. Closed-batch
compaction follows the iteration-level scheduling principle of Orca
https://www.usenix.org/conference/osdi22/presentation/yu
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ..nn.branch_pages import validate_page_options
from .branches import BranchBatch, _indices, advance_branches, fork_branches
from .prefix.store import model_revision
from .sampling import sample_next


@dataclass(frozen=True)
class BranchStep:
    """Active rows before sampling and live state after advancing survivors."""

    active: tuple[int, ...]
    advanced: tuple[int, ...]
    groups: int
    private_kv_bytes: int


@dataclass(frozen=True)
class BranchGeneration:
    """New text only, in original order, padded with -100 after each stop.

    log_probs are the model's original conditional log probabilities before
    sample filtering, matching teacher forcing. They are not behavior-policy
    probabilities for off-policy correction with truncated sampling.
    """

    tokens: Tensor
    log_probs: Tensor
    lengths: Tensor
    stopped_on_eos: Tensor
    steps: tuple[BranchStep, ...]

    @property
    def valid(self):
        """Boolean response mask including the first sampled EOS."""
        return torch.arange(self.tokens.size(1), device=self.tokens.device) < self.lengths[:, None]

    @property
    def projected_tokens(self):
        """Count tokens submitted after sampling, excluding every final token."""
        return sum(len(step.advanced) for step in self.steps)


def _eos(model, eos_token_id):
    ids = model.config.text_config.eos_token_id if eos_token_id is None else eos_token_id
    if ids is None:
        return ()
    if type(ids) is int:
        ids = (ids,)
    if not isinstance(ids, (list, tuple)) or any(
        type(i) is not int or not 0 <= i < model.config.vocab_size or i in model.config.media_ids
        for i in ids
    ):
        raise ValueError("Use ordinary vocabulary IDs for EOS or [] to disable stopping")
    return tuple(ids)


@torch.no_grad()
def generate_branches(
    model, start, max_new_tokens, *, owners=None, eos_token_id=None, chunk_size=4,
    tile_size=128, temperature=0., top_k=None, top_p=1., generator=None,
    page_size=None, max_pages=None, table_mode="rebuild",
):
    """Compact active requests after every sample without issuing private prompts.

    Start from a prepared VisualPrefix or an existing BranchBatch. With a
    VisualPrefix, owners can repeat rows to sample multiple answers. With
    an existing batch, generate once per branch. Budgets may be one integer
    or a vector aligned with the resulting requests. The model must be in
    evaluation mode. MultimodalHarness.generate_branches handles that scope.

    Only rows needing another prediction enter the decoder. No private
    state is built for a terminal token. Use advance_branches for callers
    that need to retain the post-token state, e.g. interactive beam search.
    """
    if model.training or not callable(getattr(model, "branch_prefill", None)):
        raise ValueError("Expected an evaluation model supporting shared branches")
    if type(tile_size) is not int or tile_size < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Use positive chunk_size and tile_size")
    if (not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1
            or (top_k is not None and (type(top_k) is not int or not 1 <= top_k <= model.config.vocab_size))):
        raise ValueError("Invalid sampling settings")
    initial = isinstance(start, BranchBatch)
    validate_page_options(page_size, max_pages, table_mode)
    if initial and page_size is not None:
        raise ValueError("A BranchBatch already owns its storage policy")
    versions = start._versions if initial else start.versions
    if versions != model_revision(model):
        raise ValueError("Stale prompt or branch precision, device or weights")
    if initial and owners is not None:
        raise ValueError("BranchBatch already has prompt owners")
    if owners is None:
        owners = tuple(range(len(start.logits)))
    else:
        if isinstance(owners, Tensor) and owners.ndim != 1:
            raise ValueError("Supply one owner per requested answer")
        if not isinstance(owners, (list, tuple, range, Tensor)):
            raise ValueError("Expected a sequence of prompt owners")
        owners = _indices(owners, len(owners))
        if not owners or min(owners) < 0 or max(owners) >= len(start.logits):
            raise ValueError("Invalid prompt owners")
    count = len(owners)
    limits = ((max_new_tokens,) * count if type(max_new_tokens) is int
              else _indices(max_new_tokens, count))
    if min(limits) < 0:
        raise ValueError("Expected nonnegative token budgets")
    device = start.logits.device
    tokens = torch.full((count, max(limits)), -100, dtype=torch.long, device=device)
    log_probs = torch.zeros_like(tokens, dtype=torch.float32)
    lengths = [0] * count
    stopped = [False] * count
    eos = _eos(model, eos_token_id)
    active = tuple(i for i, cap in enumerate(limits) if cap)
    source = tuple(owners[i] for i in active)
    media = [i for i in model.config.media_ids if 0 <= i < model.config.vocab_size]
    current = start if initial else None
    steps = []
    for step in range(max(limits)):
        if not active:
            break
        rows = tokens.new_tensor(active)
        if step == 0:
            logits = start.logits.index_select(0, tokens.new_tensor(source))
        else:
            logits = current.logits
        # Never edit saved logits. Sampling excludes media placeholders
        # while likelihood reporting retains the full model denominator.
        scores = logits.clone() if media else logits
        if media:
            scores[:, media] = -torch.inf
        sampled = sample_next(scores, temperature, top_k=top_k, top_p=top_p, generator=generator)
        tokens[rows, step] = sampled[:, 0]
        log_probs[rows, step] = logits.float().log_softmax(-1).gather(1, sampled)[:, 0]
        del scores, logits
        if eos:
            finished = torch.isin(sampled[:, 0], sampled.new_tensor(eos)).tolist()
        else:
            finished = [False] * len(active)
        live = []
        for slot, row in enumerate(active):
            lengths[row] += 1
            stopped[row] = finished[slot]
            if not finished[slot] and lengths[row] < limits[row]:
                live.append(slot)
        survivors = tuple(active[i] for i in live)
        if survivors:
            fresh = sampled.index_select(0, tokens.new_tensor(live))
            selected = tuple(source[i] for i in live)
            options = dict(chunk_size=chunk_size, max_tokens=chunk_size, tile_size=tile_size)
            if current is None:
                current = fork_branches(
                    model, start, fresh, None, selected, page_size=page_size, max_pages=max_pages,
                    table_mode=table_mode, **options,
                )
            else:
                current = advance_branches(model, current, fresh, parents=selected, **options)
            source = tuple(range(len(survivors)))
            groups = len(current.groups)
            memory = current.private_kv_bytes
        else:
            current = None
            groups = memory = 0
        steps.append(BranchStep(active, survivors, groups, memory))
        active = survivors
    return BranchGeneration(tokens, log_probs, tokens.new_tensor(lengths),
                            torch.tensor(stopped, device=device, dtype=torch.bool), tuple(steps))
