"""CRISP (formerly OPSDC) for concise reasoning on student-generated prefixes.

Sang et al., Algorithm 1, Eq. (2) and Appendix A.1
https://arxiv.org/html/2603.05433v8
Teacher scoring and periodic refresh
https://github.com/HJSang/CRISP_Reasoning_Compression/blob/c4a4c261c92117471f2462668649f3f40305d29d/miles/miles/rollout/crisp.py
Teacher-selected partition and optional late anchor
https://github.com/HJSang/CRISP_Reasoning_Compression/blob/c4a4c261c92117471f2462668649f3f40305d29d/miles/miles/backends/training_utils/loss/hub/crisp_topk.py
"""

from copy import deepcopy
from dataclasses import asdict, dataclass

import torch
from torch import Tensor

from ..rollout import response_mask
from .objectives import DistillationResult, _validate_responses, distillation_loss
from .sdpo import _check_ids, _check_tensor, _with_tail
from .trainer import OPDConfig, OPDTrainer, StudentTrajectory, _scoring, response_logits

__all__ = ["CRISPConfig", "CRISPTrainer", "crisp_loss"]


def _check_partition(teacher_top_k, late_anchor):
    if teacher_top_k is not None and (type(teacher_top_k) is not int or teacher_top_k < 1):
        raise ValueError("teacher_top_k must be a positive integer or None")
    if late_anchor is not None and (
        teacher_top_k is None or not isinstance(late_anchor, tuple) or len(late_anchor) != 2
        or any(type(pos) is not int for pos in late_anchor)
        or not 0 < late_anchor[0] <= late_anchor[1]
    ):
        raise ValueError("late_anchor requires teacher_top_k and integer positions 0 < start <= end")


def crisp_loss(
    student: Tensor, teacher: Tensor, tokens: Tensor, valid: Tensor, *,
    teacher_top_k: int | None = 128, late_anchor: tuple[int, int] | None = None,
    temperature: float = 1.0, chunk_size: int = 128,
) -> DistillationResult:
    """Compute reverse KL on aligned [B,T,V] logits and right-padded [B,T] actions.

    An integer k selects the Miles token mean with k teacher IDs and one
    complement bucket. None selects the original verl full-vocabulary mean
    of response means. In both cases reverse_kl reports the unweighted,
    full-vocabulary token mean. Only loss carries gradients.

    The optional Miles late anchor (start, end) tapers the KL weight from
    one to zero over zero-based response positions. Equal endpoints cut
    off at start. The denominator still counts every valid action.
    """
    _check_partition(teacher_top_k, late_anchor)
    if teacher_top_k is None:
        return distillation_loss(
            student, teacher, tokens, valid, method="reverse_kl",
            temperature=temperature, chunk_size=chunk_size,
        )
    if (student.ndim != 3 or not student.numel() or student.shape != teacher.shape
            or not student.is_floating_point() or not teacher.is_floating_point()
            or student.device != teacher.device):
        raise ValueError("Expected aligned floating [batch, time, vocab] logits on one device")
    vocab = student.size(-1)
    _validate_responses(
        tokens, valid, student.shape[:2], student.device, vocab,
        "reverse_kl", chunk_size, temperature, 0.5, 1.0,
    )
    dtype = torch.float64 if torch.float64 in (student.dtype, teacher.dtype) else torch.float32
    rows, cols = valid.nonzero(as_tuple=True)
    losses, diagnostics = [], []
    for i in range(0, rows.numel(), chunk_size):
        pos = rows[i:i + chunk_size], cols[i:i + chunk_size]
        log_s = (student[pos].to(dtype) / temperature).log_softmax(-1)
        log_t = (teacher.detach()[pos].to(dtype) / temperature).log_softmax(-1)
        if teacher_top_k < vocab:
            # Both distributions use the teacher's partition. Dense logits
            # let us sum the actual complement in log space without a floor.
            ids = log_t.topk(teacher_top_k, dim=-1).indices
            s, t = _with_tail(log_s, ids), _with_tail(log_t, ids)
            with torch.no_grad():
                diagnostics.append((log_s.exp() * (log_s - log_t)).sum(-1))
            losses.append((s.exp() * (s - t)).sum(-1))
        else:
            full = (log_s.exp() * (log_s - log_t)).sum(-1)
            losses.append(full)
            diagnostics.append(full.detach())

    values = torch.cat(losses)
    if late_anchor is not None:
        start, end = late_anchor
        weights = (cols < start) if start == end else ((end - cols).to(dtype) / (end - start)).clamp(0, 1)
        values = values * weights
    loss, reverse = values.mean(), torch.cat(diagnostics).mean()
    if not torch.isfinite(loss) or not torch.isfinite(reverse):
        raise FloatingPointError("Nonfinite CRISP divergence on a valid response position")
    matrix = values.detach().new_zeros(valid.shape).masked_scatter(valid, values.detach())
    return DistillationResult(loss, reverse, matrix, None, rows.numel())


@dataclass(frozen=True)
class CRISPConfig:
    """Use a fixed initial teacher when refresh_interval is None."""

    teacher_top_k: int | None = 128
    refresh_interval: int | None = 50
    late_anchor: tuple[int, int] | None = None
    max_new_tokens: int = 32
    eos_token_id: int | None = None
    temperature: float = 1.0
    chunk_size: int = 128
    max_grad_norm: float = 1.0

    def __post_init__(self):
        _check_partition(self.teacher_top_k, self.late_anchor)
        if self.refresh_interval is not None and (
            type(self.refresh_interval) is not int or self.refresh_interval < 1
        ):
            raise ValueError("refresh_interval must be a positive integer or None")
        self._sampling_config()

    def _sampling_config(self):
        return OPDConfig(
            max_new_tokens=self.max_new_tokens, eos_token_id=self.eos_token_id,
            temperature=self.temperature, chunk_size=self.chunk_size, max_grad_norm=self.max_grad_norm,
        )


class CRISPTrainer:
    """Distill a teacher-only concision instruction into one causal LM.

    Provide unpadded batches of original prompts and their concise variants
    using the same tokenizer. The batches may have different prompt lengths.
    Only the student samples. The teacher holds an independent model snapshot.
    """

    def __init__(self, student, optimizer, config: CRISPConfig = CRISPConfig()):
        self.student, self.optimizer, self.config = student, optimizer, config
        self.teacher = deepcopy(student).requires_grad_(False).eval()
        self._sampler = OPDTrainer(student, self.teacher, optimizer, config._sampling_config())
        self.updates = 0

    def state_dict(self, *, generator=None):
        """Return a checkpoint suitable for immediate torch.save at an update boundary.

        As with nn.Module.state_dict, the returned weights are live references.
        Include the caller's sampling generator to resume the rollout stream.
        """
        return dict(
            config=asdict(self.config), updates=self.updates,
            student=self.student.state_dict(), teacher=self.teacher.state_dict(),
            optimizer=self.optimizer.state_dict(),
            generator=None if generator is None else generator.get_state(),
        )

    def load_state_dict(self, state, *, generator=None):
        """Restore the frozen snapshot independently, even mid-refresh-window."""
        if state["config"] != asdict(self.config):
            raise ValueError("CRISP restart requires the original distillation config")
        if type(state["updates"]) is not int or state["updates"] < 0:
            raise ValueError("Invalid completed update count")
        if (state["generator"] is None) != (generator is None):
            raise ValueError("Restore with the same explicit generator policy")
        self.student.load_state_dict(state["student"], strict=True)
        self.teacher.load_state_dict(state["teacher"], strict=True)
        self.teacher.requires_grad_(False).eval()
        self.optimizer.load_state_dict(state["optimizer"])
        self.optimizer.zero_grad(set_to_none=True)
        if generator is not None:
            generator.set_state(state["generator"].cpu())
        self.updates = state["updates"]

    def _check_prompts(self, prompts, teacher_prompts=None):
        device = next(self.student.parameters()).device
        for ids in (prompts,) if teacher_prompts is None else (prompts, teacher_prompts):
            if not isinstance(ids, Tensor) or ids.ndim != 2 or not ids.numel():
                raise ValueError("Expected nonempty [batch, length] prompt IDs")
            _check_tensor(ids, (len(prompts), ids.size(1)), torch.long, device, "prompt IDs")
            _check_ids(ids, self.student.config.vocab_size)
        if (teacher_prompts is not None and prompts.shape == teacher_prompts.shape
                and (prompts == teacher_prompts).all(-1).any()):
            raise ValueError("Each teacher prompt must include the concision instruction")

    def collect(self, prompts: Tensor, *, generator=None) -> StudentTrajectory:
        """Roll out the unmodified student prompt with no teacher access."""
        self._check_prompts(prompts)
        return self._sampler.collect(prompts, generator=generator)

    def objective(
        self, prompts: Tensor, trajectory: StudentTrajectory, *, teacher_prompts: Tensor,
    ) -> DistillationResult:
        """Score identical causal response histories without updating either model."""
        if teacher_prompts is None:
            raise ValueError("Provide teacher prompts with a concision instruction")
        self._check_prompts(prompts, teacher_prompts)
        tokens, valid = trajectory.responses, trajectory.valid
        c = self.config
        if tokens.ndim != 2 or not tokens.numel() or tokens.size(0) != len(prompts):
            raise ValueError("Expected one nonempty response per prompt")
        _validate_responses(
            tokens, valid, tokens.shape, prompts.device, self.student.config.vocab_size,
            "reverse_kl", c.chunk_size, c.temperature, 0.5, 1.0,
        )
        if (valid & ~response_mask(tokens, c.eos_token_id)).any():
            raise ValueError("A response cannot continue after its first EOS")
        context = tokens.masked_fill(~valid, 0)
        with _scoring(self.student, self.teacher):
            with torch.no_grad():
                targets = response_logits(self.teacher, teacher_prompts, context)
            logits = response_logits(self.student, prompts, context)
            return crisp_loss(
                logits, targets, tokens, valid, teacher_top_k=c.teacher_top_k,
                late_anchor=c.late_anchor, temperature=c.temperature, chunk_size=c.chunk_size,
            )

    def step(self, prompts: Tensor, *, teacher_prompts: Tensor, generator=None):
        """Take one fresh student update and refresh at complete window boundaries."""
        self.optimizer.zero_grad(set_to_none=True)
        try:
            trajectory = self.collect(prompts, generator=generator)
            result = self.objective(prompts, trajectory, teacher_prompts=teacher_prompts)
            result.loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.student.parameters(), self.config.max_grad_norm, error_if_nonfinite=True,
            )
            self.optimizer.step()
            self.updates += 1
            interval = self.config.refresh_interval
            refresh = interval is not None and self.updates % interval == 0
            if refresh:
                # The next rollout starts with the new window's fixed teacher.
                self.teacher.load_state_dict(self.student.state_dict())
            return dict(
                loss=result.loss.item(), reverse_kl=result.reverse_kl.item(), tokens=result.tokens,
                grad_norm=norm.item(), updates=self.updates, teacher_refreshed=refresh,
                mean_length=result.tokens / len(prompts),
            )
        finally:
            self.optimizer.zero_grad(set_to_none=True)
