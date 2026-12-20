"""Reward, sample and token-level credit assignment for language policies.

GDPO: https://arxiv.org/abs/2601.05242
GFPO: https://arxiv.org/abs/2508.09726
STAPO: https://arxiv.org/abs/2602.15620
Distribution-guided DGPO (Jin et al.): https://arxiv.org/abs/2605.03327v1
ARPO: https://arxiv.org/abs/2507.19849
"""

import math

import torch
from torch import Tensor


@torch.no_grad()
def gdpo_advantages(rewards: Tensor, weights: Tensor | None = None, *, eps=1e-6) -> Tensor:
    """Normalize each reward within prompt, then whiten the combined batch.

    Each channel in [prompts, responses, channels] uses its own group
    statistics. A constant reward contributes zero even if other channels
    vary. Population moments avoid sample-size-dependent corrections.
    """
    if rewards.ndim != 3 or not rewards.numel() or rewards.size(1) < 2 or not rewards.is_floating_point():
        raise ValueError("Provide at least two responses per group and one score channel")
    if not rewards.isfinite().all() or not 0 < eps < math.inf:
        raise ValueError("Nonfinite rewards or invalid epsilon")
    x = rewards.double() if rewards.dtype == torch.float64 else rewards.float()
    if weights is None:
        weights = x.new_ones(x.size(-1))
    if weights.shape != (x.size(-1),) or not weights.isfinite().all():
        raise ValueError("Expected one finite weight per reward channel")
    centered = x - x.mean(1, keepdim=True)
    normalized = centered / centered.square().mean(1, keepdim=True).sqrt().clamp_min(eps)
    combined = normalized @ weights.to(x)
    combined -= combined.mean()
    # Batch reduction can leak roundoff into groups with no relative signal.
    constant = (x == x[:, :1]).all(dim=1).all(dim=1)
    combined = combined.masked_fill(constant[:, None], 0)
    return combined / combined.square().mean().sqrt().clamp_min(eps)


def gfpo_indices(mask: Tensor, sampled: int, keep: int) -> Tensor:
    """Return flat row indices for the shortest responses of each prompt.

    The stable tie break uses the original draw order. Filter before
    computing reward baselines, and never mix rows from different prompts.
    """
    if mask.ndim != 2 or mask.dtype != torch.bool or not mask.any(1).all():
        raise ValueError("Provide nonempty boolean response masks")
    if not 1 <= keep <= sampled or mask.size(0) % sampled:
        raise ValueError("Expected complete prompt groups")
    lengths = mask.sum(1).view(-1, sampled)
    order = torch.argsort(lengths, dim=1, stable=True)
    starts = torch.arange(len(lengths), device=mask.device) * sampled
    return (order[:, :keep] + starts[:, None]).flatten()


@torch.no_grad()
def stapo_mask(logp: Tensor, entropy: Tensor, advantages: Tensor, mask: Tensor, *,
               probability=1e-4, quantile=0.2) -> Tensor:
    """Silence rare low-entropy actions with strictly positive advantage."""
    if advantages.shape == mask.shape[:1]:
        advantages = advantages[:, None].expand_as(mask)
    if mask.ndim != 2 or mask.dtype != torch.bool or not mask.any():
        raise ValueError("Expected a nonempty token mask")
    if any(x.shape != mask.shape or not x[mask].isfinite().all() for x in (entropy, logp, advantages)):
        raise ValueError("Invalid active token scores")
    if not 0 < probability <= 1 or not 0 <= quantile <= 1:
        raise ValueError("Invalid probability threshold or entropy quantile")
    threshold = torch.quantile(entropy[mask].float(), quantile)
    return mask & ~((advantages > 0) & (logp < math.log(probability)) & (entropy < threshold))


@torch.no_grad()
def distribution_guidance(current: Tensor, reference: Tensor, mask: Tensor, *, temperature=1.0) -> Tensor:
    """Return unit-mean DGPO weights using squared Hellinger distance and entropy."""
    if current.ndim != 3 or reference.shape != current.shape or current.shape[:2] != mask.shape:
        raise ValueError("Expected two [responses,time,vocabulary] distributions")
    if mask.dtype != torch.bool or not mask.any(1).all() or not 0 < temperature < math.inf:
        raise ValueError("Invalid response mask or temperature")
    p = current[mask].float().log_softmax(-1)
    q = reference[mask].float().log_softmax(-1)
    distance = (1 - ((p + q) * 0.5).exp().sum(-1)).clamp(0, 1)
    entropy = -(p.exp() * p).sum(-1)
    return _guidance_weights(distance, entropy, mask, temperature)


def _guidance_weights(distance, entropy, mask, temperature):
    """Normalize active-token credit within each response, excluding padding."""
    score = (distance * entropy) / temperature
    if not score.isfinite().all():
        raise ValueError("Nonfinite vocabulary scores")
    dense = score.new_full(mask.shape, -torch.inf).masked_scatter(mask, score)
    return dense.softmax(-1) * mask.sum(1, keepdim=True)


@torch.no_grad()
def arpo_shared_credit(rewards: Tensor, nodes: Tensor) -> Tensor:
    """Average normalized returns of descendants sharing a generated node.

    Each [group, branch, time] entry identifies an action in the rollout
    tree. Use negative IDs for padding or tool observations. The same text
    on different paths requires distinct node IDs. Groups are independent.
    """
    if nodes.ndim != 3 or nodes.shape[:2] != rewards.shape or rewards.size(1) < 2:
        raise ValueError("Expected a score per branch and at least two branches")
    if nodes.dtype != torch.long or not rewards.isfinite().all() or nodes.device != rewards.device:
        raise ValueError("Invalid tree node IDs or rewards")
    advantage = rewards.float() - rewards.float().mean(1, keepdim=True)
    advantage = advantage / advantage.square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    out = advantage.new_zeros(nodes.shape)
    for i, group in enumerate(nodes):
        active = group >= 0
        _, index, count = group[active].unique(return_inverse=True, return_counts=True)
        scores = advantage[i, :, None].expand_as(group)[active]
        total = scores.new_zeros(count.shape).scatter_add_(0, index, scores)
        out[i][active] = (total / count)[index]
    return out
