"""Measure short-query grouped and paged attention under fixed KV geometry.

The one-pass and split implementations share the CUDA input layout.
Use the same queries and logical KV entries for both storage formats.
All timings include Python dispatch, validation and workspace allocation.

https://crfm.stanford.edu/2023/10/12/flashdecoding.html
https://arxiv.org/abs/2309.06180
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from ...ops import decode_splits, grouped_causal_attention, paged_causal_attention
from ..vlm.multimodal_benchmark import _measure


_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _inputs(length, heads, kv_heads, width, steps, size, device, dtype, generator):
    """Build two equivalent caches with a nontrivial physical page permutation."""
    count = (length + size - 1) // size
    options = dict(dtype=dtype, device=device, generator=generator)
    query = torch.randn((1, heads, steps, width), **options)
    storage = torch.randn((count, 2, kv_heads, size, width), **options)
    pages = torch.randperm(count, generator=generator, device=device, dtype=torch.int32)
    logical = storage.index_select(0, pages.long()).permute(1, 2, 0, 3, 4).flatten(2, 3)
    key, value = logical[:, :, :length].contiguous().unbind(0)
    return query, key.unsqueeze(0), value.unsqueeze(0), storage, pages[None]


def _oracle(q, k, v):
    """Reference for short suffixes with the causal diagonal at the lower right."""
    rows, length = q.size(2), k.size(2)
    groups = q.size(1) // k.size(1)
    columns = torch.arange(length, device=q.device)
    valid = columns[None, :] <= columns[-rows:, None]
    keys, values = (z.float().repeat_interleave(groups, dim=1) for z in (k, v))
    return F.scaled_dot_product_attention(q.float(), keys, values, attn_mask=valid)


@torch.no_grad()
def benchmark_split_decode(
    *, lengths=(512, 2048, 8192), device="cpu", dtype="float32", heads=16, kv_heads=4,
    width=64, steps=1, page_size=32, splits=None, warmup=3, repeats=9, seed=203,
):
    """Compare a single pass and a selected partition count against FP32 SDPA.

    On CPU, validate paged and contiguous PyTorch implementations. CUDA
    reports a ratio only after both implementations satisfy the same
    numerical check. Ratios above one favor the selected partition count.
    """
    target = torch.device(device)
    lengths = tuple(lengths)
    dimensions = (heads, kv_heads, width, steps, page_size, repeats, *lengths)
    if not lengths or any(type(n) is not int or n < 1 for n in dimensions):
        raise ValueError("Expected positive attention dimensions and repeat count")
    if (heads % kv_heads or max(lengths) >= 2**31 or steps > min(lengths) or width > 256
            or type(warmup) is not int or warmup < 0 or dtype not in _DTYPES):
        raise ValueError("Invalid attention geometry, precision or warmup")
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu or cuda for decode measurements")
    gpu = target.type == "cuda"
    if splits is not None and (not gpu or type(splits) is not int or not 1 <= splits <= 128):
        raise ValueError("Explicit splits require CUDA and a count between 1 and 128")
    if gpu and (not torch.cuda.is_available() or torch.version.hip):
        raise RuntimeError("The native kernels require a CUDA build of PyTorch on NVIDIA hardware")
    generator = torch.Generator(device=target).manual_seed(seed)
    scalar = _DTYPES[dtype]
    tolerance = {"float32": 3e-5, "float16": 2e-3, "bfloat16": 1.6e-2}[dtype]
    samples = []
    for length in lengths:
        q, k, v, storage, pages = _inputs(length, heads, kv_heads, width, steps, page_size,
                                         target, scalar, generator)
        expected = _oracle(q, k, v)
        if not torch.isfinite(expected).all():
            raise RuntimeError("Nonfinite SDPA reference")
        selected = (splits or decode_splits(heads * steps, length, width)) if gpu else 1
        workspace = heads * steps * (width + 2) * selected * 4 if selected > 1 else 0
        for layout in ("contiguous", "paged"):
            def run(count):
                options = {"backend": "cuda", "splits": count} if gpu else {}
                if layout == "contiguous":
                    return grouped_causal_attention(q, k, v, **options)
                return paged_causal_attention(q, storage, pages, length, **options)

            results = {}
            for label, count in ([("single", 1), ("selected", splits)] if gpu else [("torch", None)]):
                actual = run(count).float()
                error = float((expected - actual).abs().max())
                if not math.isfinite(error) or not torch.allclose(expected, actual, atol=tolerance, rtol=tolerance):
                    raise RuntimeError(f"{layout} {label} failed the SDPA check at {length} keys (error {error})")
                stats = _measure(lambda: run(count), target, warmup, repeats)
                results[label] = dict(max_abs_error=error, **stats)
            ratio = None
            if gpu and selected > 1 and results["selected"]["median_ms"] > 0:
                ratio = results["single"]["median_ms"] / results["selected"]["median_ms"]
            samples.append(dict(length=length, layout=layout, splits=selected, workspace_bytes=workspace,
                                timings=results, speedup=ratio))
    return dict(
        schema="coai.split_decode.v1", device=str(target), torch=str(torch.__version__),
        hardware=torch.cuda.get_device_name(target) if gpu else "cpu", dtype=dtype, seed=seed,
        heads=heads, kv_heads=kv_heads, width=width, steps=steps, page_size=page_size,
        warmup=warmup, repeats=repeats, atol=tolerance, rtol=tolerance, measurements=samples,
    )


def main(argv=None):
    """Write strict JSON after all storage formats pass their accuracy checks."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=_DTYPES, default="float32")
    parser.add_argument("--lengths", type=int, nargs="+", default=(512, 2048, 8192))
    for option, default in (("heads", 16), ("kv-heads", 4), ("width", 64), ("steps", 1), ("page-size", 32),
                            ("splits", None), ("warmup", 3), ("repeats", 9), ("seed", 203)):
        parser.add_argument("--" + option, type=int, default=default)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    result = benchmark_split_decode(**options)
    payload = json.dumps(result, allow_nan=False, indent=2)
    if path is not None:
        path.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
