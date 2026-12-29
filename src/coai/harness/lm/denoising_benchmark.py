"""Benchmark masked diffusion heads with fixed corruption and a CPU FP64 oracle.

The dense baseline projects every position. Selected and tiled candidates
gather only the masked hidden states before the vocabulary product.
https://arxiv.org/abs/2502.09992 and https://arxiv.org/abs/2503.09573
"""

import argparse
from dataclasses import asdict, dataclass
import math

import torch
from torch.nn import functional as F

from ...losses import MaskedDiffusionLoss
from ..ops.loss_benchmark import LossBenchmarkConfig, _candidates, _errors, run_projection_command
from ..ops.training_benchmark import fastest_eligible, measure_training_loss


@dataclass(frozen=True)
class DenoisingBenchmarkConfig(LossBenchmarkConfig):
    """Use equal-length sequences and a common mask probability per position.

    tokens counts all positions across the batch, including clean context.
    The mask is sampled once on the CPU and shared across timed trials.
    """

    batch: int = 4
    probability: float = .25
    family: str = "llada"
    mask_id: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if type(self.batch) is not int or self.batch <= 0 or self.tokens % self.batch:
            raise ValueError("The total token count must divide into complete batch rows")
        if not 0 < self.probability <= 1:
            raise ValueError("Mask probability must lie in (0, 1]")
        if self.family not in ("llada", "bd3lm"):
            raise ValueError("Choose llada or bd3lm")
        if self.vocab < 2 or type(self.reserved) is not int or not 0 <= self.reserved < self.vocab:
            raise ValueError("Reserve one valid mask ID and at least one clean class")

    @property
    def reserved(self):
        return self.vocab - 1 if self.mask_id is None else self.mask_id

    @property
    def excluded(self):
        return self.reserved if self.family == "bd3lm" else None


def _oracle(config, features, weight, tokens, selected, probability):
    """Independently normalize the clean-token distribution in FP64.

    Physically remove the absorbing class for BD3-LM. The input-gradient
    scatter and the insertion of its zero output-weight gradient are left
    to native autograd. Free each partial projection before the next one.
    """
    x = features.double().requires_grad_()
    w = weight.double().requires_grad_()
    rows, positions = selected.nonzero(as_tuple=True)
    retained = torch.arange(config.vocab, device="cpu")
    if config.excluded is not None:
        retained = retained[retained != config.excluded]
    block = max(1, (1 << 22) // len(retained))
    terms = []
    for i in range(0, len(rows), block):
        batch, index = rows[i:i + block], positions[i:i + block]
        labels = tokens[batch, index]
        projection = w
        if config.excluded is not None:
            labels = labels - (labels > config.excluded).long()
            projection = w[retained]
        logits = x[batch, index] @ projection.T
        ce = -logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)
        term = (ce / probability[batch].double()).sum() / config.tokens
        term.backward()
        terms.append(term.item())
        del term, ce, logits, projection
    return math.fsum(terms), x.grad, w.grad


def _dense(x, weight, tokens, selected, probability, excluded):
    scores = F.linear(x, weight)
    if excluded is not None:
        scores[..., excluded] = -torch.inf
    errors = F.cross_entropy(scores.flatten(0, 1), tokens.masked_fill(~selected, -100).flatten(),
                             reduction="none").view_as(tokens)
    return (errors.sum(1) / (probability * tokens.size(1))).mean()


@torch.enable_grad()
def benchmark_denoising(config: DenoisingBenchmarkConfig, tiles=None) -> dict:
    """Compare loss and both gradients at identical features and corruption."""
    device = torch.device(config.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    opts = dict(device="cpu", generator=rng)
    shape = (config.batch, config.tokens // config.batch)
    probability = torch.full((config.batch,), config.probability, dtype=torch.float32, device="cpu")
    selected = torch.rand(shape, dtype=torch.float32, **opts) < probability[:, None]
    count = selected.sum().item()
    if count == 0:
        raise ValueError("This seed selected no positions. Increase tokens or probability for a useful trial")
    tokens = torch.randint(config.vocab - 1, shape, **opts)
    tokens += (tokens >= config.reserved).long()
    x = torch.randn(*shape, config.width, dtype=torch.float32, **opts)
    weight = torch.randn(config.vocab, config.width, dtype=torch.float32, **opts).div_(config.width ** .5)
    reference = _oracle(config, x, weight, tokens, selected, probability)
    x, weight, tokens, selected, probability = (t.to(device) for t in (x, weight, tokens, selected, probability))
    x.requires_grad_()
    weight.requires_grad_()

    def check(value, gradients):
        return _errors((value, *gradients), reference)

    candidates = [("dense", None), ("selected", None)]
    for rows, cols in _candidates(config, tiles):
        tile = [min(count, rows), cols]
        if ("tiled", tile) not in candidates:
            candidates.append(("tiled", tile))
    results = []
    with torch.autocast(device_type=device.type, enabled=False):
        for name, tile in candidates:
            result = dict(method=name, tile=tile, eligible=False)
            results.append(result)
            rows = config.tokens if name == "dense" else count
            if (tile is None and config.budget_bytes is not None and not config.include_dense
                    and rows * config.vocab * 4 > config.budget_bytes):
                result.update(status="skipped", reason="untiled score matrix exceeds budget")
                continue
            policy = (MaskedDiffusionLoss() if tile is None else
                      MaskedDiffusionLoss(token_chunk_size=tile[0], vocab_chunk_size=tile[1]))

            def objective(name=name, policy=policy):
                if name == "dense":
                    return _dense(x, weight, tokens, selected, probability, config.excluded)
                return policy(x, weight, tokens, selected, probability, excluded_index=config.excluded)

            try:
                result.update(measure_training_loss(config, (x, weight), objective, check, tokens=config.tokens))
            except torch.cuda.OutOfMemoryError:
                if not cuda:
                    raise
                result.update(status="out_of_memory")
            finally:
                x.grad = weight.grad = None

    return {
        "benchmark": "masked_diffusion_fp32", "settings": asdict(config),
        "selected_tokens": count, "excluded_index": config.excluded,
        "hardware": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": str(torch.__version__), "cuda": torch.version.cuda if cuda else None,
        "threads": torch.get_num_threads(), "matmul_precision": torch.get_float32_matmul_precision(),
        "reference_loss": reference[0], "results": results, "recommendation": fastest_eligible(results),
    }


def main(argv=None):
    """Run an offline comparison without a tokenizer or a checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__, prog="coai-bench denoise")
    parser.add_argument("--family", choices=("llada", "bd3lm"), default=DenoisingBenchmarkConfig.family)
    parser.add_argument("--batch", type=int, default=DenoisingBenchmarkConfig.batch)
    parser.add_argument("--probability", type=float, default=DenoisingBenchmarkConfig.probability)
    parser.add_argument("--mask-id", type=int, help="Reserved mask ID, defaulting to the last class")
    return run_projection_command(parser, DenoisingBenchmarkConfig, benchmark_denoising, argv)
