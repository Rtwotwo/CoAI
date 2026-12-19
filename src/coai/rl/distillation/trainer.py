"""On-policy external and privileged-context self-distillation.

Student-only sampling follows GKD (https://arxiv.org/abs/2306.13649).
The shared-weight teacher uses privileged prompts only for rescoring as in
Self-Distilled Reasoner (https://arxiv.org/abs/2601.18734).
"""

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
from torch import Tensor

from ...losses.linear import _head_softcap
from ..rollout import response_mask
from .linear import _last_action_scores, linear_distillation_loss
from .objectives import METHODS, DistillationLoss, distillation_loss


@dataclass(frozen=True)
class OPDConfig:
    """Sampling and scoring share one temperature and the same vocabulary."""

    method: DistillationLoss = "reverse_kl"
    max_new_tokens: int = 32
    eos_token_id: int | None = None
    temperature: float = 1.0
    chunk_size: int = 128
    teacher_weight: float = 0.5
    beta: float = 1.0
    final_beta: float | None = None
    schedule_steps: int = 1
    gamma: float = 1.0
    max_grad_norm: float = 1.0
    # Opt into feature-level scoring. None keeps the dense logits API.
    vocab_chunk_size: int | None = None

    def __post_init__(self):
        if self.vocab_chunk_size is not None and (
            type(self.vocab_chunk_size) is not int or self.vocab_chunk_size <= 0
        ):
            raise ValueError("vocab_chunk_size must be a positive integer or None")
        counts = self.max_new_tokens, self.chunk_size, self.schedule_steps
        if any(type(v) is not int or v <= 0 for v in counts) or self.method not in METHODS:
            raise ValueError("Invalid step count or objective")
        if any(not 0 < v < math.inf for v in (self.temperature, self.beta, self.max_grad_norm)):
            raise ValueError("Expected finite positive temperature, beta and clipping bound")
        if self.final_beta is not None and not 0 < self.final_beta < math.inf:
            raise ValueError("Invalid scheduled beta")
        if not 0 <= self.gamma <= 1 or not 0 < self.teacher_weight < 1:
            raise ValueError("Invalid discount or teacher mixture weight")

    def beta_at(self, step: int) -> float:
        """Linearly interpolate a user-specified beta schedule, then hold."""
        if self.final_beta is None:
            return self.beta
        progress = min(1.0, max(0, step) / self.schedule_steps)
        return self.beta + (self.final_beta - self.beta) * progress


@dataclass(frozen=True)
class StudentTrajectory:
    responses: Tensor
    valid: Tensor


@contextmanager
def _scoring(*models):
    flags = {m: m.training for model in models for m in model.modules()}
    try:
        for model in models:
            model.eval()
        yield
    finally:
        for layer, value in flags.items():
            layer.training = value


def _response_inputs(prompt: Tensor, responses: Tensor):
    """Build a causal input with exactly one prediction row per response ID."""
    if prompt.ndim != 2 or responses.ndim != 2 or not prompt.numel() or not responses.numel():
        raise ValueError("Expected two nonempty token batches")
    if prompt.size(0) != responses.size(0):
        raise ValueError("Prompt and response batch sizes must agree")
    sequence = torch.cat((prompt, responses[:, :-1]), dim=1)
    return sequence, slice(prompt.size(1) - 1, None)


def response_logits(model, prompt: Tensor, responses: Tensor) -> Tensor:
    """Align the logit at the last prompt token with the first sampled action."""
    sequence, suffix = _response_inputs(prompt, responses)
    return model(sequence)[:, suffix]


def _response_features(model, prompt, responses):
    sequence, suffix = _response_inputs(prompt, responses)
    return model.encode(sequence)[:, suffix]


def _check_tiled_model(model):
    """Require a decoder whose final map is exactly output(encode(tokens))."""
    if not callable(getattr(model, "encode", None)) or not hasattr(model, "output"):
        raise TypeError("Tiled scoring requires a decoder with encode(tokens) and a linear output")
    if model._forward_hooks or model._forward_pre_hooks or model._backward_hooks or model._backward_pre_hooks:
        raise ValueError("Use the dense path with model-level hooks")
    _head_softcap(model.output)


class OPDTrainer:
    """Generate fresh actions, rescore once, and update the student once.

    Callers provide unpadded equal-length prompts per batch. Teacher prompts
    may have an entirely different length. Both tokenizers must assign the
    same IDs to the same tokens. Equal vocabulary size alone cannot prove this.
    """

    self_distillation = False

    def __init__(self, student, teacher, optimizer, config: OPDConfig = OPDConfig()):
        self.student, self.teacher, self.optimizer = student, teacher, optimizer
        self.config, self.updates = config, 0
        if config.vocab_chunk_size is not None:
            _check_tiled_model(student)
            _check_tiled_model(teacher)
        vocab = student.config.vocab_size
        if teacher.config.vocab_size != vocab:
            raise ValueError("Distillation requires a shared token vocabulary")
        eos = config.eos_token_id
        if eos is not None and (type(eos) is not int or not 0 <= eos < vocab):
            raise ValueError("EOS outside vocabulary")
        trainable = {p for p in student.parameters() if p.requires_grad}
        optimized = {p for group in optimizer.param_groups for p in group["params"]}
        if not trainable or not trainable <= optimized or not optimized <= set(student.parameters()):
            raise ValueError("Optimize the student parameters only")
        if not self.self_distillation and set(student.parameters()).intersection(teacher.parameters()):
            raise ValueError("Use OPSDTrainer for a shared teacher")
        if next(student.parameters()).device != next(teacher.parameters()).device:
            raise ValueError("Place both networks on the same device")

    @torch.no_grad()
    def collect(self, prompts: Tensor, *, generator=None) -> StudentTrajectory:
        """Sample the exact softmax policy without inherited top-k or beam settings."""
        if prompts.ndim != 2 or not prompts.numel() or prompts.dtype != torch.long:
            raise ValueError("Supply a nonempty matrix of int64 prompt IDs")
        with _scoring(self.student):
            cfg = self.config
            if cfg.vocab_chunk_size is not None:
                _check_tiled_model(self.student)
            seq = prompts
            done = torch.zeros(len(prompts), dtype=torch.bool, device=prompts.device)
            for _ in range(cfg.max_new_tokens):
                if cfg.vocab_chunk_size is None:
                    scores = self.student(seq)[:, -1].float() / cfg.temperature
                else:
                    scores = _last_action_scores(
                        self.student.encode(seq), self.student.output, cfg.temperature, cfg.vocab_chunk_size,
                    )
                token = torch.multinomial(scores.softmax(-1), 1, generator=generator)
                del scores
                if cfg.eos_token_id is not None:
                    token = token.masked_fill(done[:, None], cfg.eos_token_id)
                    done |= token[:, 0] == cfg.eos_token_id
                seq = torch.cat((seq, token), dim=1)
                if cfg.eos_token_id is not None and done.all():
                    break
            responses = seq[:, prompts.size(1):]
            return StudentTrajectory(responses, response_mask(responses, cfg.eos_token_id))

    def objective(self, prompts, trajectory, *, teacher_prompts=None):
        """Score one shared response under different prefixes without teacher gradients."""
        if teacher_prompts is None:
            if self.self_distillation:
                raise ValueError("Self-distillation requires privileged teacher prompts")
            teacher_prompts = prompts
        if self.self_distillation and torch.equal(prompts, teacher_prompts):
            raise ValueError("Identical conditioning would produce a trivial self-target")
        with _scoring(self.student, self.teacher):
            c = self.config
            if c.vocab_chunk_size is not None:
                _check_tiled_model(self.student)
                _check_tiled_model(self.teacher)
                responses, valid = trajectory.responses, trajectory.valid
                if valid.shape != responses.shape or valid.dtype != torch.bool or valid.device != responses.device:
                    raise ValueError("Use a boolean mask aligned with sampled tokens")
                # A masked sentinel must never reach the embedding lookup.
                context = responses.masked_fill(~valid, 0)
                with torch.no_grad():
                    targets = _response_features(self.teacher, teacher_prompts, context)
                features = _response_features(self.student, prompts, context)
                return linear_distillation_loss(
                    features, self.student.output, targets, self.teacher.output, responses, valid,
                    method=c.method, temperature=c.temperature, teacher_weight=c.teacher_weight,
                    beta=c.beta_at(self.updates), gamma=c.gamma, chunk_size=c.chunk_size,
                    vocab_chunk_size=c.vocab_chunk_size,
                )
            with torch.no_grad():
                targets = response_logits(self.teacher, teacher_prompts, trajectory.responses)
            logits = response_logits(self.student, prompts, trajectory.responses)
            return distillation_loss(
                logits, targets, trajectory.responses, trajectory.valid,
                method=c.method, temperature=c.temperature, teacher_weight=c.teacher_weight,
                beta=c.beta_at(self.updates), gamma=c.gamma, chunk_size=c.chunk_size,
            )

    def step(self, prompts, *, teacher_prompts=None, generator=None):
        """Consume exactly one on-policy trajectory without replaying stale samples."""
        self.optimizer.zero_grad(set_to_none=True)
        try:
            trajectory = self.collect(prompts, generator=generator)
            result = self.objective(prompts, trajectory, teacher_prompts=teacher_prompts)
            result.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.max_grad_norm,
                                                   error_if_nonfinite=True)
            self.optimizer.step()
            self.updates += 1
            return dict(loss=result.loss.item(), reverse_kl=result.reverse_kl.item(),
                        tokens=result.tokens, grad_norm=norm.item(), updates=self.updates)
        finally:
            self.optimizer.zero_grad(set_to_none=True)


class OPSDTrainer(OPDTrainer):
    """Use a no-grad pass of the same model conditioned on privileged information."""

    self_distillation = True

    def __init__(self, student, optimizer, config: OPDConfig = OPDConfig(method="jsd")):
        super().__init__(student, student, optimizer, config)
