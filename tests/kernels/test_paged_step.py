"""Check private and shared page reads and fused writes against full FP64 attention."""

from itertools import permutations
import math
import random

import pytest
import torch

from coai.ops.attn.paged_step import PagedStep


CUDA = torch.cuda.is_available() and not torch.version.hip
BACKENDS = ["torch"] + (["cuda"] if CUDA else [])
TOLERANCE = {torch.float32: 5e-6, torch.float16: 0.001, torch.bfloat16: 0.008}


def _dense_attention(q, k, v, past, window, chunk):
    """Evaluate a single logical history without consulting the physical page table."""
    n = past.size(1)
    groups = q.size(0) // k.size(0)
    all_k = torch.cat((past[0].transpose(0, 1), k), dim=1)
    all_v = torch.cat((past[1].transpose(0, 1), v), dim=1)
    visible = torch.arange(n + 1, device=q.device)
    mask = torch.ones_like(visible, dtype=torch.bool)
    if window:
        mask &= n - visible < window
    if chunk:
        mask &= visible // chunk == n // chunk
    keys = all_k[:, mask].double().repeat_interleave(groups, 0)
    values = all_v[:, mask].double().repeat_interleave(groups, 0)
    logits = q.double() @ keys.transpose(1, 2) / math.sqrt(q.size(-1))
    return logits.softmax(-1) @ values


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
        reference.append(_dense_attention(q[i], k[i], v[i], past, window, chunk))
    expected = store.clone()
    expected[2, append] = k[:, :, 0]
    expected[3, append] = v[:, :, 0]
    table = PagedStep(store, size, lengths, pages, backend=backend)
    assert table.positions().flatten().tolist() == list(lengths)
    assert table.table_bytes == 4 * len(lengths) * (1 + max(map(len, pages)))
    result = table.attend(1, q, k, v, scale=width ** -0.5, window=window, chunk=chunk)
    torch.testing.assert_close(store, expected, equal_nan=True, rtol=0, atol=0)
    tol = TOLERANCE[dtype]
    torch.testing.assert_close(result.double(), torch.stack(reference), rtol=tol, atol=tol)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("size,seed,window,chunk", [
    (1, 73, None, None),
    (17, 317, None, None),
    (32, 59, 79, 159),
])
def test_shared_prefix_attention_and_private_writes(backend, dtype, size, seed, window, chunk):
    device = "cpu" if backend == "torch" else "cuda"
    generator = torch.Generator(device=device).manual_seed(875)
    width = 40

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=generator).to(dtype)

    # Two requests share four full pages. Others branch earlier or start empty.
    rows = ((0, 1, 2, 3, 4), (0, 1, 2, 3, 5, 6, 7), (0, 1, 8, 9), (0, 10), (11,))
    counts = (4, 4, 2, 1, 0)
    lengths = (4 * size, 6 * size + size // 2, 4 * size - 1, size + size // 3, 0)
    # Keep the oracle in logical order and scatter each physical page exactly once.
    expected = rand(6, 15, size, 2, width)
    permutation = list(range(expected.size(1)))
    random.Random(seed).shuffle(permutation)
    store = torch.empty_like(expected)
    store[:, permutation] = expected
    pages = [[permutation[p] for p in row] for row in rows]
    step = PagedStep(store.flatten(1, 2), size, lengths, pages, backend=backend, readonly_pages=counts)
    assert step.positions().flatten().tolist() == list(lengths)
    assert step.table_bytes == 4 * len(lengths) * (1 + max(map(len, pages)))

    for layer in (0, 2):
        q = rand(len(rows), 6, 1, width)
        k, v = rand(2, len(rows), 2, 1, width)
        reference = []
        for i, (row, n) in enumerate(zip(rows, lengths, strict=True)):
            history = expected[2 * layer:2 * layer + 2, list(row)].flatten(1, 2)[:, :n]
            reference.append(_dense_attention(q[i], k[i], v[i], history, window, chunk))
            expected[2 * layer, row[-1], n % size] = k[i, :, 0]
            expected[2 * layer + 1, row[-1], n % size] = v[i, :, 0]
        actual = step.attend(layer, q, k, v, scale=width ** -0.5, window=window, chunk=chunk)
        # Check every shared prefix, stale tail, spare page and untouched layer exactly.
        torch.testing.assert_close(store[:, permutation], expected, rtol=0, atol=0)
        tol = TOLERANCE[dtype]
        torch.testing.assert_close(actual.double(), torch.stack(reference), rtol=tol, atol=tol)


@pytest.mark.parametrize("counts", [
    1, (), (1,), (0, 0, 0), (False, 0), (0, True), (1.0, 0), (0, None),
    (-1, 0), (0, -1), (2, 0), (0, 2),
])
def test_invalid_readonly_counts(counts):
    pool = torch.zeros(2, 8, 1, 16)
    with pytest.raises(ValueError, match="readonly_pages"):
        PagedStep(pool, 2, (2, 3), ((2, 0), (3, 1)), readonly_pages=counts)


@pytest.mark.parametrize("options", [{}, {"readonly_pages": None}, {"readonly_pages": (0, 0)}])
def test_private_by_default_even_for_full_history_pages(options):
    pool = torch.zeros(2, 6, 1, 16)
    with pytest.raises(ValueError, match="disjoint"):
        PagedStep(pool, 2, (2, 3), ((2, 0), (2, 1)), **options)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("row,count", [
    # A reader targets a fresh append page, a private full page or a partial append page.
    ((2, 1, 5), 1), ((7, 1, 5), 1), ((3, 1, 5), 1),
    # A private full page overlaps a shared prefix, private history or append page.
    ((0, 4, 5), 1), ((0, 7, 5), 1), ((0, 2, 5), 1),
    # An append page overlaps a reader or another writer, even at a different offset.
    ((0, 1, 6), 1), ((0, 1, 7), 1), ((0, 1, 2), 1), ((0, 1, 3), 1),
    # Repeating a page within one row is illegal even if both uses are immutable.
    ((6, 6, 5), 2), ((0, 0, 5), 2), ((0, 1, 0), 1), ((0, 1, 1), 1),
])
def test_reject_overlaps_in_every_request_order(backend, row, count):
    device = "cpu" if backend == "torch" else "cuda"
    pool = torch.zeros(2, 16, 1, 16, device=device)
    requests = ((4, (6, 4, 2), 2), (7, (6, 4, 7, 3), 2), (5, row, count))
    for order in permutations(requests):
        lengths, pages, counts = zip(*order, strict=True)
        with pytest.raises(ValueError):
            PagedStep(pool, 2, lengths, pages, backend=backend, readonly_pages=counts)
    assert not pool.any()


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
@pytest.mark.parametrize("pages,counts", [(((2, 1), (3, 0)), None), (((2, 1), (2, 0)), (1, 1))])
def test_stream_boundary_prevents_publication(pages, counts):
    pool = torch.zeros(2, 8, 1, 16, device="cuda")
    step = PagedStep(pool, 2, (2, 3), pages, backend="cuda", readonly_pages=counts)
    x = pool.new_ones((2, 1, 1, 16))
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError, match="stream"):
        step.attend(0, x, x, x, scale=1.)
    assert not pool.any()
