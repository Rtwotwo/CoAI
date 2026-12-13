"""Bounded dynamic sampling for DAPO-style prompt groups."""
# DAPO reference: https://arxiv.org/abs/2503.14476

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice

import torch
from torch import Tensor
from torch.nn import functional as F

from ..rollout import Rollout


@dataclass(frozen=True)
class DynamicBatch:
    """A complete training batch and the effort spent obtaining it.

    sampled_groups includes all prompts in the final sampling round.
    informative_groups also counts extra eligible groups discarded at the
    batch boundary. No group is split during selection.
    """

    rollout: Rollout
    rounds: int
    sampled_groups: int
    informative_groups: int


def _gather_groups(parts: list[tuple[Rollout, Tensor]]) -> Rollout:
    """Right-pad early-stopped generations before combining independent samples.

    Padding has a valid token ID so embedding lookup is defined. Its mask
    is always false, excluding the synthetic suffix from every reduction.
    """
    width = max(batch.mask.size(1) for batch, _ in parts)
    first = parts[0][0]

    def gather(field: str) -> Tensor:
        rows = []
        for batch, indices in parts:
            selected = getattr(batch, field).index_select(0, indices)
            if selected.ndim == 2:
                selected = F.pad(selected, (0, width - batch.mask.size(1)))
            rows.append(selected)
        return torch.cat(rows)

    return Rollout(
        tokens=gather("tokens"), prompt_length=first.prompt_length,
        mask=gather("mask"), old_log_probs=gather("old_log_probs"),
        advantages=gather("advantages"), rewards=gather("rewards"),
        reference=None if first.reference is None else gather("reference"),
    )


def select_dynamic_groups(
    batches: Iterable[Rollout], *, group_size: int, target_groups: int, max_batches: int,
) -> DynamicBatch:
    """Consume a lazy stream until enough groups have nonconstant rewards.

    For binary rewards this retains groups with both successes and failures.
    For continuous feedback, including length shaping, compare the final
    rewards used to compute advantages. All samples must come from the same
    behavior policy before any optimizer step.
    """
    if group_size < 2 or target_groups < 1 or max_batches < 1:
        raise ValueError("Use groups of at least two and positive collection limits")
    sampled = eligible = kept = 0
    parts = []
    signature = None
    for step, batch in enumerate(islice(batches, max_batches), 1):
        current = (batch.prompt_length, batch.tokens.device, batch.reference is not None)
        if signature is not None and current != signature:
            raise ValueError("All batches must agree on prompt width, device and reference policy")
        signature = current
        n = batch.tokens.size(0)
        if not n or n % group_size or batch.old_values is not None:
            raise ValueError("Expected complete critic-free rollout groups")
        if not batch.rewards.isfinite().all():
            raise ValueError("Dynamic sampling requires finite rewards")
        prompts = batch.tokens[:, :batch.prompt_length].reshape(-1, group_size, batch.prompt_length)
        if not torch.equal(prompts, prompts[:, :1].expand_as(prompts)):
            raise ValueError("Members of a group must have identical prompt IDs")
        scores = batch.rewards.reshape(-1, group_size)
        valid = scores.amax(dim=1) > scores.amin(dim=1)
        groups = valid.nonzero(as_tuple=True)[0]
        sampled += scores.size(0)
        eligible += groups.numel()
        chosen = groups[:target_groups - kept]
        if chosen.numel():
            offsets = torch.arange(group_size, device=chosen.device)
            indices = (chosen[:, None] * group_size + offsets).flatten()
            parts.append((batch, indices))
            kept += chosen.numel()
        if kept == target_groups:
            return DynamicBatch(_gather_groups(parts), step, sampled, eligible)
    raise RuntimeError(
        f"Insufficient informative groups ({kept}/{target_groups} from {sampled} prompts). "
        "No partial batch was returned."
    )
