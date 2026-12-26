"""Self-Distillation Policy Optimization (SDPO) on fresh student responses.

Hübotter et al., Eqs. (1)-(2), Algorithm 1 and Table 2
https://arxiv.org/html/2601.20802v2
https://self-distillation.github.io/SDPO
Reference loss, feedback selection and teacher updates
https://github.com/lasgroup/SDPO/blob/main/verl/trainer/ppo/core_algos.py
https://github.com/lasgroup/SDPO/blob/main/verl/trainer/ppo/ray_trainer.py
https://github.com/lasgroup/SDPO/blob/main/verl/workers/actor/dp_actor.py
"""

from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence

from ..rollout import response_mask
from .objectives import DistillationResult
from .trainer import OPDConfig, OPSDTrainer, StudentTrajectory, _scoring, response_logits

__all__ = ["SDPOConfig", "SDPOFeedback", "SDPOTrainer", "sdpo_loss"]

_Method = Literal["reverse_kl", "jsd", "sampled"]


def _check_options(method, temperature, chunk_size, top_k):
    if method not in ("reverse_kl", "jsd", "sampled"):
        raise ValueError("Expected reverse_kl, jsd or sampled")
    if not 0 < temperature < math.inf or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Expected finite positive temperature and positive integer chunk_size")
    if top_k is not None and (type(top_k) is not int or top_k < 1 or method == "sampled"):
        raise ValueError("top_k requires a positive integer and a distribution loss")


def _check_tensor(value, shape, dtype, device, name):
    if (not isinstance(value, Tensor) or value.shape != shape
            or value.dtype != dtype or value.device != device):
        raise ValueError(f"Expected {name} with shape {tuple(shape)} and dtype {dtype} on {device}")


def _check_ids(ids, vocab):
    if ((ids < 0) | (ids >= vocab)).any():
        raise ValueError("Token ID outside the shared vocabulary")


def _with_tail(log_probs, indices):
    # Use the complement directly to retain tiny tail mass even when the
    # selected probabilities round to one. Both models use the student's IDs.
    tail = log_probs.scatter(-1, indices, -math.inf).logsumexp(-1, keepdim=True)
    return torch.cat((log_probs.gather(-1, indices), tail), dim=-1)


def _empty_result(anchor, mask, dtype, with_credit):
    # An empty slice supplies a differentiable zero even for masked NaNs.
    zero = anchor.unsqueeze(0)[:0].sum(dtype=dtype)
    matrix = anchor.new_zeros(mask.shape, dtype=dtype)
    credit = torch.zeros_like(matrix) if with_credit else None
    return DistillationResult(zero, zero.detach(), matrix, credit, 0)


def sdpo_loss(
    student_logits: Tensor, teacher_logits: Tensor, tokens: Tensor | None = None,
    valid: Tensor | None = None, *, method: _Method = "reverse_kl",
    temperature: float = 1.0, chunk_size: int = 128, top_k: int | None = None,
) -> DistillationResult:
    """Average over selected response positions in aligned [B, T, V] logits.

    Both inputs predict the same student actions from the same response
    history. The caller has already removed prompt and modality positions.
    The optional boolean [B, T] mask may contain holes or wholly excluded rows.
    Pass int64 sampled IDs for signed credit (log teacher minus log student).
    They are required for the sampled score-function surrogate. Only loss
    retains gradients. reverse_kl always measures the full distributions.
    """
    _check_options(method, temperature, chunk_size, top_k)
    if (student_logits.ndim != 3 or not student_logits.numel()
            or teacher_logits.shape != student_logits.shape
            or not student_logits.is_floating_point() or not teacher_logits.is_floating_point()
            or teacher_logits.device != student_logits.device):
        raise ValueError("Expected aligned floating [batch, time, vocab] logits on one device")
    shape, vocab = student_logits.shape[:2], student_logits.size(-1)
    device = student_logits.device
    if top_k is not None and top_k > vocab:
        raise ValueError("top_k exceeds the shared vocabulary")
    if valid is None:
        valid = torch.ones(shape, dtype=torch.bool, device=device)
    _check_tensor(valid, shape, torch.bool, device, "valid")
    if tokens is not None:
        _check_tensor(tokens, shape, torch.long, device, "tokens")
        _check_ids(tokens[valid], vocab)
    elif method == "sampled":
        raise ValueError("The sampled estimator requires student tokens")

    dtype = torch.float64 if torch.float64 in (student_logits.dtype, teacher_logits.dtype) else torch.float32
    rows, cols = valid.nonzero(as_tuple=True)
    if not rows.numel():
        return _empty_result(student_logits, valid, dtype, tokens is not None)
    matrix = student_logits.new_zeros(shape, dtype=dtype)
    credit = torch.zeros_like(matrix) if tokens is not None else None

    losses, diagnostics = [], []
    for i in range(0, rows.numel(), chunk_size):
        pos = rows[i:i + chunk_size], cols[i:i + chunk_size]
        log_p = (student_logits[pos].to(dtype) / temperature).log_softmax(-1)
        log_q = (teacher_logits.detach()[pos].to(dtype) / temperature).log_softmax(-1)
        if tokens is not None:
            action = tokens[pos].unsqueeze(-1)
            score = log_p.gather(-1, action).squeeze(-1)
            advantage = log_q.gather(-1, action).squeeze(-1) - score.detach()
            credit[pos] = advantage

        if top_k is not None and top_k < vocab:
            keep = log_p.detach().topk(top_k, dim=-1).indices
            p, q = _with_tail(log_p, keep), _with_tail(log_q, keep)
        else:
            p, q = log_p, log_q
        if method == "sampled":
            loss = -advantage * score
        elif method == "jsd":
            mixture = torch.logaddexp(p, q) - math.log(2)
            loss = 0.5 * (p.exp() * (p - mixture) + q.exp() * (q - mixture)).sum(-1)
        else:
            loss = (p.exp() * (p - q)).sum(-1)
        losses.append(loss)
        if method == "reverse_kl" and p is log_p:
            diagnostics.append(loss.detach())
        else:
            with torch.no_grad():
                diagnostics.append((log_p.exp() * (log_p - log_q)).sum(-1))

    values = torch.cat(losses)
    loss, reverse = values.mean(), torch.cat(diagnostics).mean()
    if not torch.isfinite(loss) or not torch.isfinite(reverse):
        raise FloatingPointError("Nonfinite SDPO loss or divergence on a selected token")
    matrix[rows, cols] = values.detach()
    return DistillationResult(loss, reverse, matrix, credit, rows.numel())


@dataclass(frozen=True)
class SDPOFeedback:
    """One environment result per rollout, on the prompt device.

    tokens and valid describe optional [B, F] feedback. success marks
    verified solutions. Optional int64 group_ids partition identical prompts.
    loss_mask selects a subset of response positions without changing history.
    """

    tokens: Tensor | None = None
    valid: Tensor | None = None
    success: Tensor | None = None
    group_ids: Tensor | None = None
    loss_mask: Tensor | None = None


@dataclass(frozen=True)
class SDPOConfig:
    """On-policy SDPO. Set ema_rate to blend the updated student into a copy."""

    method: _Method = "reverse_kl"
    max_new_tokens: int = 32
    eos_token_id: int | None = None
    temperature: float = 1.0
    chunk_size: int = 128
    max_grad_norm: float = 1.0
    top_k: int | None = None
    ema_rate: float | None = None
    solution_prefix: tuple[int, ...] = ()
    feedback_prefix: tuple[int, ...] = ()
    reprompt_suffix: tuple[int, ...] = ()
    allow_self_solution: bool = False
    feedback_only_without_solution: bool = True

    def __post_init__(self):
        _check_options(self.method, self.temperature, self.chunk_size, self.top_k)
        if self.ema_rate is not None and not 0 < self.ema_rate <= 1:
            raise ValueError("ema_rate must be in (0, 1]")
        if type(self.allow_self_solution) is not bool or type(self.feedback_only_without_solution) is not bool:
            raise ValueError("Expected boolean solution and feedback options")
        for section in (self.solution_prefix, self.feedback_prefix, self.reprompt_suffix):
            if not isinstance(section, tuple) or any(type(x) is not int or x < 0 for x in section):
                raise ValueError("Template fragments must be tuples of nonnegative token IDs")
        self._sampling_config()

    def _sampling_config(self):
        return OPDConfig(
            method=self.method, max_new_tokens=self.max_new_tokens, eos_token_id=self.eos_token_id,
            temperature=self.temperature, chunk_size=self.chunk_size, max_grad_norm=self.max_grad_norm,
        )


def _reprompts(prompts, sample, feedback, config, vocab):
    """Return unpadded teacher contexts and the mask of supervised actions."""
    size, device = len(prompts), prompts.device
    tokens, valid = feedback.tokens, feedback.valid
    if tokens is not None:
        if tokens.ndim != 2:
            raise ValueError("Expected a [batch, length] feedback matrix")
        _check_tensor(tokens, (size, tokens.size(1)), torch.long, device, "feedback tokens")
        if valid is None:
            valid = torch.ones_like(tokens, dtype=torch.bool)
        _check_tensor(valid, tokens.shape, torch.bool, device, "feedback mask")
        _check_ids(tokens[valid], vocab)
    elif valid is not None:
        raise ValueError("A feedback mask requires feedback tokens")

    mask = sample.valid.clone()
    if feedback.loss_mask is not None:
        _check_tensor(feedback.loss_mask, mask.shape, torch.bool, device, "loss_mask")
        mask &= feedback.loss_mask
    # Never infer groups from batch order. Explicit IDs can split matching
    # questions, but cannot make different questions share a solution.
    solutions, keys = {}, []
    if feedback.group_ids is not None:
        _check_tensor(feedback.group_ids, (size,), torch.long, device, "group_ids")
    if feedback.success is not None:
        _check_tensor(feedback.success, (size,), torch.bool, device, "success")
        ids = feedback.group_ids.tolist() if feedback.group_ids is not None else [0] * size
        keys = [(group, tuple(prompt)) for group, prompt in zip(ids, prompts.tolist())]
        for j in feedback.success.nonzero().flatten().tolist():
            demo = sample.responses[j, sample.valid[j]]
            if config.eos_token_id is not None:
                demo = demo[demo != config.eos_token_id]
            if demo.numel():
                solutions.setdefault(keys[j], []).append((j, demo))

    solution_prefix = prompts.new_tensor(config.solution_prefix)
    feedback_prefix = prompts.new_tensor(config.feedback_prefix)
    suffix = prompts.new_tensor(config.reprompt_suffix)
    prefixes = []
    active = mask.any(dim=1).tolist()
    for i, question in enumerate(prompts):
        if not active[i]:
            prefixes.append(question)
            continue
        parts = [question]
        if solutions:
            for j, demo in solutions.get(keys[i], ()):
                if i != j or config.allow_self_solution:
                    parts.extend((solution_prefix, demo))
                    break
        if tokens is not None and (len(parts) == 1 or not config.feedback_only_without_solution):
            hint = tokens[i, valid[i]]
            if hint.numel():
                parts.extend((feedback_prefix, hint))
        if len(parts) == 1:
            mask[i] = False
            prefixes.append(question)
        else:
            prefixes.append(torch.cat([*parts, suffix]))
    return prefixes, mask


@torch.no_grad()
def _teacher_logits(model, prefixes, sample):
    """Right pad only after joining each context to its own response history."""
    rows = [torch.cat((prefix, response[valid][:-1]))
            for prefix, response, valid in zip(prefixes, sample.responses, sample.valid)]
    logits = model(pad_sequence(rows, batch_first=True))
    device = logits.device
    start = torch.tensor([len(prefix) - 1 for prefix in prefixes], device=device)
    positions = start[:, None] + torch.arange(sample.responses.size(1), device=device)
    positions.masked_fill_(~sample.valid, 0)
    return logits[torch.arange(len(rows), device=device)[:, None], positions]


class SDPOTrainer:
    """Sample unpadded questions, obtain feedback, then rescore the same actions.

    Repeat a prompt in the input batch to sample multiple attempts. A callback
    receives copies of the prompts and StudentTrajectory and returns SDPOFeedback
    or a dense feedback token matrix. A batch without targets skips the update.
    """

    def __init__(self, student, optimizer, config: SDPOConfig = SDPOConfig()):
        self._sampler = OPSDTrainer(student, optimizer, config._sampling_config())
        self.student, self.optimizer, self.config = student, optimizer, config
        self.updates = 0
        vocab = student.config.vocab_size
        if config.top_k is not None and config.top_k > vocab:
            raise ValueError("top_k exceeds the shared vocabulary")
        if any(i >= vocab for i in config.solution_prefix + config.feedback_prefix + config.reprompt_suffix):
            raise ValueError("Template ID outside the shared vocabulary")
        self.teacher = student if config.ema_rate is None else deepcopy(student).requires_grad_(False).eval()

    def _check_prompts(self, prompts):
        if prompts.ndim != 2 or not prompts.numel():
            raise ValueError("Expected nonempty [batch, length] prompts")
        _check_tensor(prompts, prompts.shape, torch.long, next(self.student.parameters()).device, "prompts")
        _check_ids(prompts, self.student.config.vocab_size)

    def collect(self, prompts: Tensor, *, generator=None) -> StudentTrajectory:
        """Sample only the student, before the environment sees any response."""
        self._check_prompts(prompts)
        return self._sampler.collect(prompts, generator=generator)

    def objective(
        self, prompts: Tensor, trajectory: StudentTrajectory, feedback: SDPOFeedback | Tensor,
    ) -> DistillationResult:
        """Score a fresh trajectory without stepping the optimizer or EMA."""
        self._check_prompts(prompts)
        cfg, vocab = self.config, self.student.config.vocab_size
        responses, valid = trajectory.responses, trajectory.valid
        if responses.ndim != 2 or not responses.numel() or responses.size(0) != len(prompts):
            raise ValueError("Expected a nonempty response for each prompt")
        _check_tensor(responses, responses.shape, torch.long, prompts.device, "responses")
        _check_tensor(valid, responses.shape, torch.bool, prompts.device, "response mask")
        if not valid[:, 0].all() or (valid[:, 1:] & ~valid[:, :-1]).any():
            raise ValueError("Responses must be nonempty and right padded")
        if (valid & ~response_mask(responses, cfg.eos_token_id)).any():
            raise ValueError("Response includes tokens after the first EOS")
        _check_ids(responses[valid], vocab)
        if isinstance(feedback, Tensor):
            feedback = SDPOFeedback(tokens=feedback)
        if not isinstance(feedback, SDPOFeedback):
            raise ValueError("Return SDPOFeedback or a feedback token matrix")
        prefixes, mask = _reprompts(prompts, trajectory, feedback, cfg, vocab)
        if not mask.any():
            anchor = next(p for p in self.student.parameters() if p.requires_grad)
            dtype = torch.float64 if anchor.dtype == torch.float64 else torch.float32
            return _empty_result(anchor, mask, dtype, True)
        with _scoring(self.student, self.teacher):
            # The loss mask may exclude legitimate history tokens. Only
            # trajectory padding should be removed from the causal inputs.
            context = responses.masked_fill(~valid, 0)
            targets = _teacher_logits(self.teacher, prefixes, trajectory)
            logits = response_logits(self.student, prompts, context)
            return sdpo_loss(
                logits, targets, responses, mask,
                method=cfg.method, temperature=cfg.temperature, chunk_size=cfg.chunk_size, top_k=cfg.top_k,
            )

    @torch.no_grad()
    def _update_teacher(self):
        if self.config.ema_rate is not None:
            for target, source in zip(self.teacher.parameters(), self.student.parameters(), strict=True):
                target.lerp_(source, self.config.ema_rate)

    def step(
        self, prompts: Tensor, feedback_fn: Callable[[Tensor, StudentTrajectory], SDPOFeedback | Tensor],
        *, generator=None,
    ):
        """Run one environment interaction and at most one optimizer update."""
        self.optimizer.zero_grad(set_to_none=True)
        try:
            sample = self.collect(prompts, generator=generator)
            with torch.no_grad():
                snapshot = StudentTrajectory(sample.responses.clone(), sample.valid.clone())
                feedback = feedback_fn(prompts.clone(), snapshot)
            result = self.objective(prompts, sample, feedback)
            norm = 0.0
            if result.tokens:
                result.loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
                ).item()
                self.optimizer.step()
                self.updates += 1
                self._update_teacher()
            return dict(loss=result.loss.item(), reverse_kl=result.reverse_kl.item(),
                        tokens=result.tokens, grad_norm=norm, updates=self.updates)
        finally:
            self.optimizer.zero_grad(set_to_none=True)
