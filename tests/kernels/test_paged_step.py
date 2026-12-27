"""Check independent page reads and fused writes against full FP64 attention."""

import math
import random

import pytest
import torch

from coai.kernels.paged_step import PagedStep


CUDA = torch.cuda.is_available() and not torch.version.hip
BACKENDS = ["torch"] + (["cuda"] if CUDA else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("width,size,window,chunk", [
    (1, 1, None, None),
    (31, 7, None, 17),
    (64, 16, 1, None),
    (80, 15, 96, None),
    (128, 32, None, None),
    (256, 64, 133, 241),
])
def test_staged_append_and_attention(backend, dtype, width, size, window, chunk):
    device = "cpu" if backend == "torch" else "cuda"
    generator = torch.Generator(device=device).manual_seed(930)
    # Include a new page, a partially filled page and many empty splits.
    lengths = (0, size - 1, size, 240, 529)
    blocks = sum(n // size + 1 for n in lengths) + 3
    permutation = list(range(blocks))
    random.Random(267).shuffle(permutation)
    pages = [[permutation.pop() for _ in range(n // size + 1)] for n in lengths]
    store = torch.full((6, blocks * size, 2, width), math.nan, dtype=dtype, device=device)

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=generator).to(dtype)

    def projection(heads):
        return rand(len(lengths), heads, 1, 2 * width)[..., 1::2]

    q, k, v = projection(6), projection(2), projection(2)
    reference = []
    append = []
    for i, (n, ids) in enumerate(zip(lengths, pages, strict=True)):
        tokens = [p * size + j for p in ids for j in range(size)]
        past = rand(2, n, 2, width)
        if n:
            store[2:4, tokens[:n]] = past
        append.append(tokens[n])
        all_k = torch.cat((past[0].transpose(0, 1), k[i]), dim=1)
        all_v = torch.cat((past[1].transpose(0, 1), v[i]), dim=1)
        visible = torch.arange(n + 1, device=device)
        mask = torch.ones_like(visible, dtype=torch.bool)
        if window:
            mask &= n - visible < window
        if chunk:
            mask &= visible // chunk == n // chunk
        keys = all_k[:, mask].double().repeat_interleave(3, 0)
        values = all_v[:, mask].double().repeat_interleave(3, 0)
        logits = q[i].double() @ keys.transpose(1, 2) / math.sqrt(width)
        reference.append(logits.softmax(-1) @ values)
    expected = store.clone()
    expected[2, append] = k[:, :, 0]
    expected[3, append] = v[:, :, 0]
    table = PagedStep(store, size, lengths, pages, backend=backend)
    assert table.positions().flatten().tolist() == list(lengths)
    assert table.table_bytes == 4 * len(lengths) * (1 + max(map(len, pages)))
    result = table.attend(1, q, k, v, scale=width ** -0.5, window=window, chunk=chunk)
    torch.testing.assert_close(store, expected, equal_nan=True, rtol=0, atol=0)
    tol = {torch.float32: 5e-6, torch.float16: 0.001, torch.bfloat16: 0.008}[dtype]
    torch.testing.assert_close(result.double(), torch.stack(reference), rtol=tol, atol=tol)


@pytest.mark.parametrize("lengths,rows", [
    ([], []), ([2], [[0]]), ([-1], [[0]]), ([1], [[-1]]), ([1], [[2]]),
    ([2], [[0, 0]]), ([1, 0], [[1], [1]]), ([True], [[0]]), ([1], [[False]]),
])
def test_malformed_tables_never_write(lengths, rows):
    pool = torch.zeros(2, 4, 1, 16)
    with pytest.raises(ValueError):
        PagedStep(pool, 2, lengths, rows)
    assert not pool.any()


def test_guard_projection_and_storage_contracts():
    pool = torch.zeros(2, 4, 1, 16)
    step = PagedStep(pool, 2, (1,), [[1]])
    x = torch.ones(1, 1, 1, 16)
    for bad in (x.double(), x.unsqueeze(0), x[..., :8], pool[:1, :1], x.clone().requires_grad_()):
        with pytest.raises(ValueError):
            step.attend(0, bad, x, x, scale=1.)
    for opts in (dict(scale=float("nan")), dict(scale=1., window=0), dict(scale=1., chunk=True)):
        with pytest.raises(ValueError):
            step.attend(0, x, x, x, **opts)
    with pytest.raises(ValueError, match="NVIDIA"):
        PagedStep(pool, 2, [1], [[0]], backend="cuda")
    with pytest.raises(ValueError, match="Layer"):
        step.attend(1, x, x, x, scale=1.)
    assert not pool.any()


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_stream_boundary_prevents_publication():
    pool = torch.zeros(2, 4, 1, 16, device="cuda")
    step = PagedStep(pool, 2, (1,), [[1]], backend="cuda")
    x = pool.new_ones((1, 1, 1, 16))
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
        step.attend(0, x, x, x, scale=1.)
    assert not pool.any()
