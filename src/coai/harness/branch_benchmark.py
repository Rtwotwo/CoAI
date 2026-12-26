"""Measure grouped causal text extensions of complete multimodal prompts.

The paired singleton uses exactly the same attention and last-token head.
Ordinary model.decode additionally projects every private time step.
The interface and baseline are described in docs/branches.md.
Reference https://arxiv.org/abs/2402.05099
"""

import argparse
import json
from pathlib import Path

import torch

from ..models import (
    AutoConfig, AutoModelForImageTextToText, Gemma3Processor, Idefics3Processor, LoopVLProcessor,
    PaliGemmaProcessor, Qwen2_5_VLProcessor, Qwen3VLProcessor,
)
from ..models.vision_language.qwen2_5_vl import Video as TimedVideo
from ..models.vision_language.qwen3_vl import Video
from .multimodal import MultimodalHarness
from .multimodal_benchmark import _measure


_FAMILIES = ("qwen2_5_vl", "qwen3_vl", "gemma3", "loopvl", "idefics3", "paligemma", "paligemma2")


def _workload(family, device, seed, text_length, requests, width):
    rng = torch.Generator().manual_seed(seed)
    if family in ("paligemma", "paligemma2"):
        # Both workloads route through the same upstream architecture ID.
        kind = "gemma2" if family == "paligemma2" else "gemma"
        cfg = AutoConfig.for_model("paligemma", text_config={
            "model_type": kind, "max_position_embeddings": max(8192, text_length + width + 64),
        })
    else:
        cfg = AutoConfig.for_model(family)
    if family == "qwen2_5_vl":
        # Leave room for media markers and time coordinates even when
        # the question itself fills the tiny model's default context.
        span = text_length + width + 64
        if span > cfg.text_config.max_position_embeddings:
            cfg = AutoConfig.for_model(family, text_config={"max_position_embeddings": span})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForImageTextToText.from_config(cfg).eval().to(device)
    pixels = torch.randn((3, 16, 24), generator=rng).to(device)
    question = torch.randint(5, 97, (text_length,), generator=rng).tolist()
    if family in ("paligemma", "paligemma2"):
        prompt = PaliGemmaProcessor(cfg)([question], [pixels[:, :, :16]], device=device)
    elif family == "loopvl":
        prompt = LoopVLProcessor(cfg)([question], images=[[pixels]], headers=[[4]], device=device)
    elif family == "idefics3":
        prompt = Idefics3Processor(cfg)([[[4], pixels[:, :, :16], question]], device=device)
    elif family == "qwen2_5_vl":
        clip = torch.randn((3, 3, 16, 16), generator=rng).to(device)
        prompt = Qwen2_5_VLProcessor(cfg)([[[4], pixels, TimedVideo(clip, 2.), question]], device=device)
    elif family == "gemma3":
        prompt = Gemma3Processor(cfg)([[[4], pixels, question]], device=device)
    else:
        clip = torch.randn((3, 3, 16, 16), generator=rng).to(device)
        video = Video(clip, [[7], [8]])
        prompt = Qwen3VLProcessor(cfg)([[[4], pixels, video, question]], device=device)
    # Use at least one longest suffix and a mix of shorter siblings.
    sizes = [width - (i % 4) * width // 4 for i in range(requests)]
    suffixes = torch.randint(5, 97, (requests, width), generator=rng).to(device)
    for row, size in enumerate(sizes):
        suffixes[row, size:] = -100
    return model, prompt, suffixes, sizes


def _check(model, serial, grouped, singleton):
    """Check each returned delta and continued logits before recording timings."""
    errors = dict(logits=0., kv=0., decode=0.)

    def compare(kind, actual, expected):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)
        if actual.numel():
            errors[kind] = max(errors[kind], (actual - expected).abs().max().item())

    for i, (target, original) in enumerate(serial):
        follow = original.next_position.new_tensor([[9, 11, 15]])
        next_logits, _ = model.decode(follow, original)
        for batch in (grouped, singleton):
            compare("logits", batch.logits[i], target)
            state = batch.materialize(model, i)
            torch.testing.assert_close(state.key_mask, original.key_mask)
            torch.testing.assert_close(state.next_position, original.next_position)
            for a, b in zip(state.kv.layers, original.kv.layers, strict=True):
                for name in ("key", "value"):
                    compare("kv", a[name], b[name])
            compare("decode", model.decode(follow, state)[0], next_logits)
    return errors


@torch.no_grad()
def benchmark_branches(
    *, family="qwen3_vl", device="cpu", text_length=64, requests=8, width=16,
    chunk_size=4, max_tokens=512, tile_size=128, warmup=1, repeats=3, seed=142,
):
    """Compare incremental latency, retained KV and peak live CUDA allocation.

    Reuse one already prepared owner. Timed functions exclude the vision
    and prompt prefills. Each timing includes the scheduler and also any
    explicitly requested materialization. Trial outputs never accumulate.
    """
    device = torch.device(device)
    if family not in _FAMILIES or device.type not in ("cpu", "cuda"):
        raise ValueError("Use a supported conditional generator on CPU or CUDA")
    if (any(type(n) is not int or n < 1 for n in (
        text_length, requests, width, chunk_size, max_tokens, tile_size, repeats,
    )) or type(warmup) is not int or warmup < 0 or max_tokens < width):
        raise ValueError("Use positive dimensions, nonnegative warmup and max_tokens >= width")
    model, prompt, suffixes, sizes = _workload(family, device, seed, text_length, requests, width)
    harness = MultimodalHarness(model, chunk_size=chunk_size)
    single = MultimodalHarness(model, chunk_size=1)
    prefix = harness.prepare(prompt)

    def serial():
        issued = []
        for i, size in enumerate(sizes):
            logits, cache = model.decode(suffixes[i:i + 1, :size], prefix.cache)
            issued.append((logits[0, -1].clone(), cache))
            del logits
        return issued

    def run(engine=harness):
        return engine.fork(prefix, suffixes, sizes, max_tokens=max_tokens, tile_size=tile_size)

    def issue(indices):
        branches = run()
        return branches.logits, [branches.materialize(model, index) for index in indices]

    baseline, grouped, singleton = serial(), run(), run(single)
    errors = _check(model, baseline, grouped, singleton)
    prefix_bytes = prefix.cache.kv.nbytes
    serial_bytes = sum(state.kv.nbytes for _, state in baseline)
    private = grouped.private_kv_bytes
    assert singleton.private_kv_bytes == private
    groups = [dict(width=g.width, rows=list(g.indices), padded_tokens=g.padded_tokens) for g in grouped.groups]
    del baseline, grouped, singleton

    trials = {
        "serial_decode": serial,
        "singleton": lambda: run(single),
        "grouped": run,
        "grouped_issue_one": lambda: issue([0]),
        "grouped_issue_all": lambda: issue(range(requests)),
    }
    timings = {name: _measure(fn, device, warmup, repeats) for name, fn in trials.items()}
    return dict(
        family=family, device=str(device), accelerator=torch.cuda.get_device_name(device)
        if device.type == "cuda" else None, torch_version=str(torch.__version__),
        dtype=str(model.embedding.weight.dtype), seed=seed, synthetic=True,
        text_length=text_length, prompt_width=prefix.cache.length, next_position=prefix.cache.next_position.item(),
        sizes=sizes, requests=requests, width=width, chunk_size=chunk_size, max_tokens=max_tokens,
        tile_size=tile_size, warmup=warmup, repeats=repeats, groups=groups,
        kv_bytes=dict(prompt=prefix_bytes, private=private, grouped=prefix_bytes + private,
                      issued=serial_bytes, issued_with_prompt=prefix_bytes + serial_bytes),
        max_abs_error=errors, timings=timings,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=_FAMILIES, default="qwen3_vl")
    parser.add_argument("--device", default="cpu")
    for name, default in (("text-length", 64), ("requests", 8), ("width", 16), ("chunk-size", 4),
                          ("max-tokens", 512), ("tile-size", 128), ("warmup", 1), ("repeats", 3),
                          ("seed", 142)):
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    payload = json.dumps(benchmark_branches(**options), indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf8") as stream:
            stream.write(payload + "\n")
    print(payload)
    return 0
