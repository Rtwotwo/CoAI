"""Measure exact dense and tiled on-policy distillation from two model heads.

Both paths score the same synthetic FP32 response and compute gradients for
the student features and head. The detached teacher is projected inside each
trial. Backbone execution, sampling and optimizer state are excluded.

Reference geometry
------------------
https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json
https://arxiv.org/abs/2306.13649
"""

import argparse
from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from ...rl.distillation import distillation_loss, linear_distillation_loss
from .loss_benchmark import LossBenchmarkConfig, _candidates, _errors, run_projection_command
from .training_benchmark import fastest_eligible, measure_training_loss


@dataclass(frozen=True)
class DistillationBenchmarkConfig(LossBenchmarkConfig):
    """Extend the vocabulary benchmark with an independent teacher width."""

    tokens: int = 64
    vocab: int = 4096
    width: int = 64
    teacher_width: int = 96
    method: str = "jsd"
    temperature: float = 1.0
    teacher_weight: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if type(self.teacher_width) is not int or self.teacher_width < 1:
            raise ValueError("Use a positive integer teacher width")
        if self.method not in ("jsd", "forward_kl", "reverse_kl"):
            raise ValueError("Choose a full-distribution objective")
        if not 0 < self.temperature < math.inf or not 0 < self.teacher_weight < 1:
            raise ValueError("Use a positive temperature and a teacher fraction in (0, 1)")


def _reference(x, w, teacher, target, cfg):
    """Use native double-precision KL and autograd on complete vocabulary rows.

    Row batches limit the CPU workspace. Each row includes all classes.
    The oracle never invokes either CoAI loss implementation. The teacher
    and student projections can have unrelated input widths.
    """
    x = x.double().requires_grad_()
    w = w.double().requires_grad_()
    teacher, target = teacher.double(), target.double()
    size = max(1, (1 << 20) // cfg.vocab)
    totals = []
    for start in range(0, cfg.tokens, size):
        span = slice(start, start + size)
        lp = (F.linear(x[span], w) / cfg.temperature).log_softmax(-1)
        lq = (F.linear(teacher[span], target) / cfg.temperature).log_softmax(-1)
        if cfg.method == "forward_kl":
            total = F.kl_div(lp, lq, reduction="sum", log_target=True)
        elif cfg.method == "reverse_kl":
            total = F.kl_div(lq, lp, reduction="sum", log_target=True)
        else:
            fraction = cfg.teacher_weight
            log_mix = torch.logsumexp(
                torch.stack((lp + math.log1p(-fraction), lq + math.log(fraction))), 0,
            )
            total = (1 - fraction) * F.kl_div(log_mix, lp, reduction="sum", log_target=True)
            total = total + fraction * F.kl_div(log_mix, lq, reduction="sum", log_target=True)
            del log_mix
        (total / cfg.tokens).backward()
        totals.append(total.item())
        del lp, lq, total
    return math.fsum(totals) / cfg.tokens, x.grad.float(), w.grad.float()


def _head(weight, device, *, trainable):
    """Adopt a fixed matrix without consuming the user's random stream."""
    head = nn.Linear(weight.size(1), weight.size(0), bias=False, device="meta")
    head.weight = nn.Parameter(weight.to(device), requires_grad=trainable)
    return head


@torch.enable_grad()
def benchmark_distillation(config: DistillationBenchmarkConfig, tiles=None) -> dict:
    """Run every candidate with a shared oracle, seed and resident inputs."""
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if tiles is None:
        tiles = [(32, 4096), (128, 8192)]
    candidates = list(_candidates(config, tiles))
    generator = torch.Generator(device="cpu").manual_seed(config.seed)

    def sample(n, width):
        return torch.randn(n, width, device="cpu", generator=generator, dtype=torch.float32)

    x = sample(config.tokens, config.width)
    w = sample(config.vocab, config.width) / math.sqrt(config.width)
    teacher = sample(config.tokens, config.teacher_width)
    target = sample(config.vocab, config.teacher_width) / math.sqrt(config.teacher_width)
    with torch.autocast(device_type="cpu", enabled=False):
        reference = _reference(x, w, teacher, target, config)
    student_head = _head(w, device, trainable=True)
    teacher_head = _head(target, device, trainable=False)
    x = x.unsqueeze(0).to(device).requires_grad_()
    teacher = teacher.unsqueeze(0).to(device)
    ids = torch.randint(config.vocab, (1, config.tokens), generator=generator, device="cpu").to(device)
    valid = torch.ones_like(ids, dtype=torch.bool)
    options = dict(method=config.method, temperature=config.temperature, teacher_weight=config.teacher_weight)

    def check(loss, grads):
        if any(grad is None for grad in grads):
            return False, {"missing_gradient": True}
        return _errors((loss, grads[0].squeeze(0), grads[1]), reference)

    results = []
    with torch.autocast(device_type=device.type, enabled=False):
        for tile in [None, *candidates]:
            row = dict(method="dense" if tile is None else "tiled",
                       tile=None if tile is None else list(tile), eligible=False)
            results.append(row)
            # Both distributions coexist. Their scores alone give a lower
            # bound, not a forecast of the forward and backward peak.
            floor = 8 * (config.tokens * config.vocab if tile is None else math.prod(tile))
            if (config.budget_bytes is not None and floor > config.budget_bytes
                    and not (tile is None and config.include_dense)):
                row.update(status="skipped", reason="student and teacher score tiles exceed budget")
                continue

            def objective(tile=tile):
                if tile is None:
                    return distillation_loss(
                        student_head(x), teacher_head(teacher), ids, valid, **options,
                    ).loss
                return linear_distillation_loss(
                    x, student_head, teacher, teacher_head, ids, valid,
                    chunk_size=tile[0], vocab_chunk_size=tile[1], **options,
                ).loss

            try:
                row.update(measure_training_loss(config, (x, student_head.weight), objective,
                                                  check, tokens=config.tokens))
            except torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
                row.update(status="out_of_memory")
            finally:
                x.grad = student_head.weight.grad = None

    return {
        "benchmark": "linear_distillation_fp32",
        "settings": asdict(config),
        "hardware": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda if cuda else None,
        "threads": torch.get_num_threads(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "reference_loss": reference[0],
        "dense_pair_bytes": 8 * config.tokens * config.vocab,
        "student_weight_gradient_bytes": 4 * config.width * config.vocab,
        "results": results,
        "recommendation": fastest_eligible(results),
    }


def main(argv=None):
    """Use the same reporting and allocation policy as the language-head benchmark."""
    parser = argparse.ArgumentParser(description=__doc__, prog="coai-bench distill")
    parser.add_argument("--method", choices=("jsd", "forward_kl", "reverse_kl"), default="jsd")
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--teacher-weight", type=float, default=0.5)
    parser.add_argument("--teacher-width", type=int, default=DistillationBenchmarkConfig.teacher_width)
    return run_projection_command(parser, DistillationBenchmarkConfig, benchmark_distillation, argv)
