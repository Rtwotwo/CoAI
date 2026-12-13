"""Report causal alignment, gradient accuracy and logical cache storage.

Run this standalone comparison after changing a projection, cache layout or
attention implementation. It uses seeded synthetic data without checkpoints.
The optional CUDA comparisons require hardware support for both FP16 Flash
SDPA and Triton; they deliberately fail instead of falling back to CPU.
"""

import argparse
from itertools import product

import torch
from torch.nn import functional as functional

from coai import CausalLM, DecoderConfig
from coai.nn import (
    SparseAttention, YaRN, attend, chunk_delta_scan, delta_scan, online_attention,
    scaled_attention,
)

PATTERNS = (
    "dense", "window", "strided", "sink", "diff", "mla", "mla_nope",
    "kda", "delta", "dsa", "block", "nsa", "csa", "csa_reuse", "hca",
    "alibi", "nope", "linear", "retention", "gla", "ssm", "mamba2",
    "dilated", "pyramid", "relative", "rwkv",
    "v4_csa", "v4_hca", "indexed_mla", "indexed_mla_reuse", "msa2",
)


def compare_windows() -> None:
    """Materialize an independent full mask for each static sparse layout."""
    query, key, value = torch.randn(3, 2, 4, 17, 8)
    columns = torch.arange(17)
    distance = columns[:, None] - columns
    largest = 0.0
    count = 0
    for window, block, sinks, stride in product((1, 5, 18), (1, 4, 20), (0, 3, 20), (0, 1, 4)):
        visible = (distance < window) | (columns < sinks)
        if stride:
            visible |= columns.remainder(stride) == 0
        allowed = visible & (distance >= 0)
        reference = functional.scaled_dot_product_attention(query, key, value, attn_mask=allowed)
        result = SparseAttention(window, block, sinks, stride)(query, key, value)
        torch.testing.assert_close(result, reference)
        largest = max(largest, (reference - result).abs().max().item())
        count += 1
    print(f"Static masks: {count} layouts, maximum absolute error {largest:.3g}")


def compare_online() -> None:
    """Exercise rectangular causal alignment and fully masked query rows."""
    for length, causal in product((1, 8, 17), (True, False)):
        query = torch.randn(2, 3, length, 8)
        key, value = torch.randn(2, 2, 3, 17, 8)
        visible = torch.rand(length, 17) > 0.3
        visible[0] = False
        reference, _ = scaled_attention(query, key, value, visible, causal=causal)
        result = online_attention(query, key, value, visible, causal=causal, tile=3)
        torch.testing.assert_close(result, reference)
        torch.testing.assert_close(attend(query, key, value, mask=visible, causal=causal), reference)
    print("Online and SDPA: aligned with eager scores")


def compare_recurrences() -> None:
    """Compare both output paths and vector-Jacobian products including final memory."""
    for channels in (1, 8):
        arguments = [
            torch.randn(2, 11, 3, 8),
            functional.normalize(torch.randn(2, 11, 3, 8), dim=-1),
            torch.randn(2, 11, 3, 4),
            torch.rand(2, 11, 3, channels),
            torch.rand(2, 11, 3, 1),
            torch.randn(2, 3, 8, 4),
        ]
        for item in arguments:
            item.requires_grad_()
        sequential, memory = delta_scan(*arguments)
        chunked, final = chunk_delta_scan(*arguments, chunk_size=4)
        torch.testing.assert_close(sequential, chunked, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(memory, final, atol=2e-5, rtol=1e-4)
        baseline = torch.autograd.grad(sequential.sum() + memory.sum(), arguments)
        actual = torch.autograd.grad(chunked.sum() + final.sum(), arguments)
        for left, right in zip(baseline, actual):
            torch.testing.assert_close(left, right, atol=2e-4, rtol=2e-4)
    print("Delta and KDA: output, memory and six input gradients aligned")


@torch.no_grad()
def compare_cache() -> None:
    """Compare complete decoding with uneven prefills and independently branched prefixes."""
    tokens = torch.randint(37, (2, 19))
    print(f"{'pattern':<14} {'layers':>6} {'cache bytes':>14} {'max error':>12}")
    for name in (*PATTERNS, "hybrid"):
        modes = PATTERNS if name == "hybrid" else (name,)
        if name == "csa_reuse":
            modes = ("csa", "csa_reuse")
        elif name == "indexed_mla_reuse":
            modes = ("indexed_mla", "indexed_mla_reuse")
        config = DecoderConfig(
            37, dim=32, hidden_dim=48, heads=4, kv_heads=2, layers=len(modes), patterns=modes,
            window=3, block_size=3, sinks=2, stride=3, top_k=2, depth_steps=2,
            attention_steps=1 if "csa_reuse" in modes or "indexed_mla_reuse" in modes else 2,
            latent_rank=9, heavy_compression_rate=5, index_pool_size=1,
            delta_chunk_size=5, yarn=YaRN(16, 2), output_gate=True, qk_norm=True,
        )
        model = CausalLM(config).eval()
        reference = model(tokens)
        cache = None
        pieces = []
        for start, end in ((0, 1), (1, 6), (6, 11), (11, 18), (18, 19)):
            logits, cache = model.decode(tokens[:, start:end], cache)
            pieces.append(logits)
        actual = torch.cat(pieces, 1)
        torch.testing.assert_close(actual, reference, atol=5e-5, rtol=2e-4)
        rows = torch.tensor([1, 0, 1])
        extension = torch.randint(37, (3, 1))
        branch, _ = model.decode(extension, cache.select(rows))
        full = model(torch.cat((tokens[rows], extension), 1))[:, -1:]
        torch.testing.assert_close(branch, full, atol=5e-5, rtol=2e-4)
        maximum = (actual - reference).abs().max().item()
        print(f"{name:<14} {len(modes):6} {cache.nbytes:14} {maximum:12.3g}")


@torch.no_grad()
def compare_cuda() -> None:
    """Compare fused GPU paths to PyTorch outputs, not wall-clock performance."""
    from coai.nn.triton_window import triton_window_attention

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA comparisons requested, but CUDA is not available")
    query, key, value = torch.randn(3, 2, 4, 137, 64, dtype=torch.float16, device="cuda")
    flash = attend(query, key, value, causal=True, backend="flash")
    dense = attend(query, key, value, causal=True, backend="eager")
    torch.testing.assert_close(flash, dense, atol=5e-3, rtol=5e-3)
    for window in (1, 17, 63, 160):
        result = triton_window_attention(query, key, value, window)
        reference = SparseAttention(window)(query, key, value)
        torch.testing.assert_close(result, reference, atol=5e-3, rtol=5e-3)
    print("Flash SDPA and Triton windows aligned")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Also require Flash SDPA and Triton")
    args = parser.parse_args()
    torch.manual_seed(17)
    torch.set_num_threads(1)
    compare_windows()
    compare_online()
    compare_recurrences()
    compare_cache()
    if args.cuda:
        compare_cuda()
