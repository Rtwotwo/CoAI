"""Measure a single Qwen3.5 Gated DeltaNet layer with ragged prompts.

Run from an installed checkout. The row loop reproduces the earlier CoAI
algorithm. Both paths include mask handling, a convolution and the scan.
See https://arxiv.org/abs/2412.06464 for the underlying recurrence.
"""

import argparse
import json
from statistics import median
from time import perf_counter

import torch

from coai import Qwen3_5Config
from coai.cache_utils import LayerCache
from coai.models.language.qwen3_5.modeling_qwen3_5 import Qwen3_5LinearAttention
from coai.nn.attention.linear import RecurrentBatch


def row_loop(mixer, x, valid):
    """Reference for nonempty rows, with independent state for each request."""
    outputs, rows = [], []
    for index, row in enumerate(x.split(1)):
        selected = valid[index].nonzero(as_tuple=True)[0]
        snapshot = LayerCache({}, 0)
        active = mixer(row.index_select(1, selected), snapshot)
        outputs.append(torch.zeros_like(row).index_copy(1, selected, active))
        rows.append(snapshot.current)
    return torch.cat(outputs, 0), {key: torch.cat([row[key] for row in rows]) for key in rows[0]}


def grouped(mixer, x, valid):
    """Include all planning overhead, even though a decoder shares the layout."""
    return RecurrentBatch.from_mask(valid).run(
        mixer, x, previous={}, offset=0, use_cache=True, empty_state=mixer._empty_row,
    )


def measure(operation, device, repeats):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(3):
        operation()
    sync()
    if device.type == "cuda":
        base = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        operation()
        sync()
        samples.append((perf_counter() - start) * 1000)
    peak = torch.cuda.max_memory_allocated(device) - base if device.type == "cuda" else None
    return dict(median_ms=median(samples), peak_extra_bytes=peak, samples_ms=samples)


def run(device, repeats, training):
    """Validate identical inputs and state before collecting wall times."""
    torch.manual_seed(3)
    mixer = Qwen3_5LinearAttention(Qwen3_5Config().text_config).train(training).to(device)
    x = torch.randn(16, 64, 64, device=device, requires_grad=training)
    pads = torch.tensor([0, 16, 32, 48] * 4, device=device)
    valid = torch.arange(64, device=device)[None] >= pads[:, None]

    def step(fn):
        mixer.zero_grad(set_to_none=True)
        x.grad = None
        out, state = fn(mixer, x, valid)
        if training:
            out.square().mean().backward()
        return out.detach(), {k: v.detach() for k, v in state.items()}

    ref = step(row_loop)
    gradients = [p.grad.detach().clone() for p in (x, *mixer.parameters())] if training else []
    batch = step(grouped)
    torch.testing.assert_close(ref, batch, atol=2e-5, rtol=2e-5)
    for grad, parameter in zip(gradients, (x, *mixer.parameters())):
        torch.testing.assert_close(grad, parameter.grad, atol=2e-6, rtol=2e-4)
    errors = {"output": (ref[0] - batch[0]).abs().max().item()}
    for key in ref[1]:
        errors[key] = (ref[1][key] - batch[1][key]).abs().max().item()
    del ref, batch, gradients
    return {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "shape": list(x.shape), "lengths": valid.sum(1).tolist(),
        "training": training, "max_abs": errors, "warmup": 3,
        "row_loop": measure(lambda: step(row_loop), device, repeats),
        "grouped": measure(lambda: step(grouped), device, repeats),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--training", action="store_true")
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("Use at least one measured repetition")
    torch.set_num_threads(1)
    with torch.set_grad_enabled(options.training):
        print(json.dumps(run(torch.device(options.device), options.repeats, options.training), indent=2))
