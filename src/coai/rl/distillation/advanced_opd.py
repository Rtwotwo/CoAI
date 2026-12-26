"""Entropy-Aware On-Policy Distillation (EOPD), Jin et al., ICML 2026.

Equations (7)-(10) and Algorithm 1, https://arxiv.org/html/2603.07079v2
Proceedings, https://proceedings.mlr.press/v306/jin26e.html
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor

from .objectives import DistillationResult, _validate_responses
from .trainer import OPDConfig, OPDTrainer, StudentTrajectory, _scoring, response_logits


@dataclass(frozen=True)
class EOPDResult(DistillationResult):
    """Detached per-action diagnostics. Credit is the signed PPO advantage."""

    teacher_entropy: Tensor
    high_entropy: Tensor
    forward_kl: Tensor
    clipped: Tensor


@dataclass(frozen=True)
class EOPDTrajectory(StudentTrajectory):
    """Behavior log probabilities stay fixed across student minibatch updates."""

    old_log_probs: Tensor


def _check_options(top_k, entropy_threshold, alpha, clip_epsilon):
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if not 0 <= entropy_threshold < math.inf or not 0 <= alpha < math.inf:
        raise ValueError("Expected finite nonnegative entropy threshold and forward KL weight")
    if not 0 < clip_epsilon < 1:
        raise ValueError("clip_epsilon must lie in (0, 1)")


def _clipped_loss(log_ratio, advantage, epsilon):
    # Eq. (8) clips only favorable changes. Apply the bound before exp so
    # an already clipped positive advantage cannot produce inf * 0 in backward.
    lower, upper = math.log1p(-epsilon), math.log1p(epsilon)
    clipped = ((advantage > 0) & (log_ratio > upper)) | ((advantage < 0) & (log_ratio < lower))
    effective = torch.where(clipped, log_ratio.clamp(lower, upper), log_ratio)
    return -advantage * effective.masked_fill(advantage == 0, 0).exp(), clipped


def eopd_loss(
    student: Tensor, teacher: Tensor, tokens: Tensor, valid: Tensor, *,
    old_log_probs: Tensor | None = None, top_k: int = 16, entropy_threshold: float = 0.8,
    alpha: float = 1.0, clip_epsilon: float = 0.2, temperature: float = 1.0, chunk_size: int = 128,
) -> EOPDResult:
    """Score aligned [B,T,V] logits on right-padded student responses [B,T].

    Supply sampled behavior log probabilities at the rollout temperature.
    Omit them only when scoring a fresh rollout before any policy change.
    Teacher and behavior scores are constants. Only loss carries gradients.
    Algorithm 1 averages over all valid actions, including each first EOS.
    """
    _check_options(top_k, entropy_threshold, alpha, clip_epsilon)
    if student.ndim != 3 or not student.numel() or teacher.shape != student.shape:
        raise ValueError("Expected aligned nonempty [batch, time, vocab] logits")
    if not student.is_floating_point() or not teacher.is_floating_point() or teacher.device != student.device:
        raise ValueError("Expected floating point logits on the same device")
    actions = _validate_responses(
        tokens, valid, student.shape[:2], student.device, student.size(-1),
        method="sampled", chunk_size=chunk_size, temperature=temperature, teacher_weight=0.5, beta=1.0,
    )
    dtype = torch.float64 if student.dtype == torch.float64 else torch.float32
    if old_log_probs is not None:
        if (old_log_probs.shape != valid.shape or old_log_probs.device != student.device
                or not old_log_probs.is_floating_point()):
            raise ValueError("Expected aligned floating point behavior log probabilities")
        old_log_probs = old_log_probs.detach()[valid].to(dtype)
        if not torch.isfinite(old_log_probs).all() or (old_log_probs > 0).any():
            raise ValueError("Invalid behavior log probability on a valid token")

    rows, cols = valid.nonzero(as_tuple=True)
    losses, divergences, advantages, entropies, forwards, clips = [], [], [], [], [], []
    for start in range(0, actions.numel(), chunk_size):
        span = slice(start, start + chunk_size)
        pos = rows[span], cols[span]
        ids = actions[span, None]
        log_s = (student[pos].to(dtype) / temperature).log_softmax(-1)
        log_t = (teacher.detach()[pos].to(dtype) / temperature).log_softmax(-1)
        current = log_s.gather(1, ids).squeeze(1)
        old = current.detach() if old_log_probs is None else old_log_probs[span]
        advantage = log_t.gather(1, ids).squeeze(1) - old
        surrogate, clipped = _clipped_loss(current - old, advantage, clip_epsilon)

        # Eqs. (9)-(10). Compute the gate before truncation. The student
        # retains its full softmax denominator even for k=1.
        entropy = -(log_t.exp() * log_t).sum(-1)
        active = entropy > entropy_threshold
        values, indices = log_t[active].topk(min(top_k, log_t.size(-1)), dim=-1)
        target = values.log_softmax(-1)
        selected = log_s[active].gather(1, indices)
        divergence = (target.exp() * (target - selected)).sum(-1)
        forward = torch.zeros_like(entropy).masked_scatter(active, divergence)
        losses.append(surrogate + alpha * forward)
        divergences.append((log_s.detach().exp() * (log_s.detach() - log_t)).sum(-1))
        advantages.append(advantage)
        entropies.append(entropy)
        forwards.append(forward.detach())
        clips.append(clipped)

    values = torch.cat(losses)
    loss, reverse = values.mean(), torch.cat(divergences).mean()
    if not torch.isfinite(loss) or not torch.isfinite(reverse):
        raise FloatingPointError("Nonfinite EOPD score on a valid token")

    def aligned(parts):
        return parts[0].new_zeros(valid.shape).masked_scatter(valid, torch.cat(parts))

    entropy = aligned(entropies)
    return EOPDResult(
        loss=loss, reverse_kl=reverse, token_loss=aligned([values.detach()]),
        credit=aligned(advantages), tokens=actions.numel(), teacher_entropy=entropy,
        high_entropy=entropy > entropy_threshold, forward_kl=aligned(forwards), clipped=aligned(clips),
    )


@dataclass(frozen=True)
class EOPDConfig:
    """Paper defaults for k, tau and alpha. None uses one full-batch update."""

    top_k: int = 16
    entropy_threshold: float = 0.8
    alpha: float = 1.0
    clip_epsilon: float = 0.2
    minibatch_size: int | None = None
    max_new_tokens: int = 32
    eos_token_id: int | None = None
    temperature: float = 1.0
    chunk_size: int = 128
    max_grad_norm: float = 1.0

    def __post_init__(self):
        _check_options(self.top_k, self.entropy_threshold, self.alpha, self.clip_epsilon)
        if self.minibatch_size is not None and (type(self.minibatch_size) is not int or self.minibatch_size < 1):
            raise ValueError("Expected a positive minibatch size or None")
        self.sampling_config()

    def sampling_config(self):
        """Delegate shared sampling options and validation to CoAI."""
        return OPDConfig(
            max_new_tokens=self.max_new_tokens, eos_token_id=self.eos_token_id,
            temperature=self.temperature, chunk_size=self.chunk_size, max_grad_norm=self.max_grad_norm,
        )


class EOPDTrainer:
    """Sample once per batch, then update on each disjoint prompt minibatch."""

    def __init__(self, student, teacher, optimizer, config: EOPDConfig = EOPDConfig()):
        self._sampler = OPDTrainer(student, teacher, optimizer, config.sampling_config())
        self.student, self.teacher, self.optimizer = student, teacher, optimizer
        self.config, self.updates = config, 0

    @torch.no_grad()
    def collect(self, prompts: Tensor, *, generator=None) -> EOPDTrajectory:
        """Snapshot sampled log probabilities before any optimizer step."""
        sample = self._sampler.collect(prompts, generator=generator)
        with _scoring(self.student):
            logits = response_logits(self.student, prompts, sample.responses)
            logp = (logits.float() / self.config.temperature).log_softmax(-1)
            old = logp.gather(-1, sample.responses.unsqueeze(-1)).squeeze(-1)
        return EOPDTrajectory(sample.responses, sample.valid, old.masked_fill(~sample.valid, 0))

    def objective(self, prompts: Tensor, trajectory: EOPDTrajectory) -> EOPDResult:
        """Rescore identical causal prefixes, keeping the external teacher fixed."""
        c = self.config
        responses, valid = trajectory.responses, trajectory.valid
        if valid.shape != responses.shape or valid.dtype != torch.bool or valid.device != responses.device:
            raise ValueError("Expected an aligned boolean response mask")
        context = responses.masked_fill(~valid, 0)
        with _scoring(self.student, self.teacher):
            with torch.no_grad():
                targets = response_logits(self.teacher, prompts, context)
            logits = response_logits(self.student, prompts, context)
            return eopd_loss(
                logits, targets, responses, valid, old_log_probs=trajectory.old_log_probs,
                top_k=c.top_k, entropy_threshold=c.entropy_threshold, alpha=c.alpha,
                clip_epsilon=c.clip_epsilon, temperature=c.temperature, chunk_size=c.chunk_size,
            )

    def step(self, prompts: Tensor, *, generator=None):
        """Run one rollout iteration and report token-weighted minibatch metrics."""
        self.optimizer.zero_grad(set_to_none=True)
        try:
            batch = self.collect(prompts, generator=generator)
            size = self.config.minibatch_size or len(prompts)
            order = torch.randperm(len(prompts), device=prompts.device, generator=generator)
            tokens = high = clipped = 0
            loss = reverse = norm_sum = 0.0
            batches = order.split(size)
            for indices in batches:
                sample = EOPDTrajectory(batch.responses[indices], batch.valid[indices], batch.old_log_probs[indices])
                report = self.objective(prompts[indices], sample)
                report.loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
                )
                self.optimizer.step()
                self.updates += 1
                self.optimizer.zero_grad(set_to_none=True)
                tokens += report.tokens
                loss += report.loss.item() * report.tokens
                reverse += report.reverse_kl.item() * report.tokens
                norm_sum += norm.item()
                high += report.high_entropy.sum().item()
                clipped += report.clipped.sum().item()
            return dict(
                loss=loss / tokens, reverse_kl=reverse / tokens, tokens=tokens, updates=self.updates,
                grad_norm=norm_sum / len(batches), high_entropy_fraction=high / tokens,
                clip_fraction=clipped / tokens,
            )
        finally:
            self.optimizer.zero_grad(set_to_none=True)
