"""Check the NVRTC projection against dense PyTorch and the original tiled loss."""

import pytest
import torch
from torch.nn import functional as F

from coai.ops.loss.linear_ce import linear_cross_entropy
from coai.losses.linear import linear_cross_entropy as tiled


cuda = pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None,
                          reason="Requires NVIDIA CUDA")


def test_input_contract():
    x, w, y = torch.randn(2, 4), torch.randn(3, 4), torch.tensor([0, 1])
    with pytest.raises(RuntimeError, match="CUDA"):
        linear_cross_entropy(x, w, y)
    for args in ((x, w.T, y), (x, w[:0], y), (x, w, y.int()), (x, w, y[:, None])):
        with pytest.raises(ValueError):
            linear_cross_entropy(*args)
    with pytest.raises(TypeError):
        linear_cross_entropy(x, w.double(), y)
    for options in (dict(token_chunk_size=0), dict(vocab_chunk_size=True),
                    dict(ignore_index=0.5), dict(reduction="batch")):
        with pytest.raises(ValueError):
            linear_cross_entropy(x, w, y, **options)


@cuda
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("features,head", [
    (torch.float32, torch.float32), (torch.float16, torch.float16),
    (torch.bfloat16, torch.bfloat16), (torch.float16, torch.float32),
    (torch.float32, torch.bfloat16),
])
def test_uneven_tiles_and_autocast(features, head, reduction):
    if torch.bfloat16 in (features, head) and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    rng = torch.Generator(device="cuda").manual_seed(43)
    x = torch.randn(4, 3, 17, device="cuda", dtype=features, generator=rng).transpose(0, 1).requires_grad_()
    w = torch.randn(17, 2051, device="cuda", dtype=head, generator=rng).div_(4).T.requires_grad_()
    # Class 3 still participates in the partition. The last tile has one class.
    y = torch.tensor([[0, 3, 2050], [1024, 1025, 3], [1, 42, 2049], [5, 1025, 9]], device="cuda").T
    options = dict(ignore_index=3, reduction=reduction, token_chunk_size=4, vocab_chunk_size=1025)
    dense = F.cross_entropy(F.linear(x.float(), w.float()).transpose(1, 2), y,
                            ignore_index=3, reduction=reduction)
    baseline = tiled(x, w, y, **options)
    with torch.autocast("cuda", dtype=torch.float16):
        actual = linear_cross_entropy(x, w, y, **options)
    assert actual.dtype == torch.float32
    upstream = (torch.randn(4, 3, device="cuda", generator=rng).T
                if reduction == "none" else actual.new_tensor(-1.75))
    grads = torch.autograd.grad(actual, (x, w), upstream)
    assert not grads[0][y == 3].count_nonzero()
    assert grads[1][3].count_nonzero()
    for reference in (dense, baseline):
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-6)
        expected = torch.autograd.grad(reference, (x, w), upstream)
        for got, want in zip(grads, expected, strict=True):
            rtol = max(2e-5, 2 * torch.finfo(want.dtype).eps)
            torch.testing.assert_close(got, want, atol=2e-6, rtol=rtol)


@cuda
@pytest.mark.parametrize("train_hidden", [True, False])
def test_side_stream_large_common_offset_and_frozen_operand(train_hidden):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.tensor([[1e7, 1.], [1e7, -1.]], device="cuda", requires_grad=train_hidden)
        w = torch.tensor([[1., -3.], [1., 0.], [1., 4.], [1., 4.]], device="cuda",
                         requires_grad=not train_hidden)
        labels = torch.tensor([3, 0], device="cuda")
        value = linear_cross_entropy(x, w, labels, token_chunk_size=1, vocab_chunk_size=1)
        expected = F.cross_entropy(x @ w.T, labels)
        operand = x if train_hidden else w
        grad, = torch.autograd.grad(value, operand)
        reference, = torch.autograd.grad(expected, operand)
    stream.synchronize()
    torch.testing.assert_close(value, expected)
    torch.testing.assert_close(grad, reference, atol=1e-6, rtol=1e-5)


@cuda
@pytest.mark.parametrize("count", [0, 7])
def test_empty_and_ignored_rows(count):
    x = torch.full((count, 5), torch.nan, device="cuda", dtype=torch.float16, requires_grad=True)
    w = torch.randn(11, 5, device="cuda", requires_grad=True)
    y = torch.full((count,), -100, dtype=torch.long, device="cuda")
    loss = linear_cross_entropy(x, w, y)
    assert loss.requires_grad and loss.item() == 0.
    dx, dw = torch.autograd.grad(loss, (x, w))
    assert dx.dtype == x.dtype and dw.dtype == w.dtype
    assert not dx.count_nonzero() and not dw.count_nonzero()


@cuda
def test_invalid_targets():
    x = torch.ones(2, 4, device="cuda")
    w = torch.ones(3, 4, device="cuda")
    for label in (-1, 3, 2**32):
        with pytest.raises(ValueError, match="outside"):
            linear_cross_entropy(x, w, torch.tensor([-100, label], device="cuda"))


@cuda
def test_only_row_statistics_saved_and_one_score_buffer_per_pass(monkeypatch):
    x = torch.randn(11, 7, device="cuda", requires_grad=True)
    w = torch.randn(8201, 7, device="cuda", requires_grad=True)
    y = torch.arange(len(x), device="cuda") * 820
    expected = F.cross_entropy(x @ w.T, y)
    dx, dw = torch.autograd.grad(expected, (x, w))
    saved, buffers = [], set()
    mm = torch.mm

    def record(a, b, *, out):
        assert out.shape[0] <= 5 and out.shape[1] <= 4097
        buffers.add(out.data_ptr())
        return mm(a, b, out=out)

    def pack(tensor):
        saved.append(tensor)
        return tensor

    monkeypatch.setattr(torch, "mm", record)
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = linear_cross_entropy(x, w, y, token_chunk_size=5, vocab_chunk_size=4097)
    assert len(buffers) == 1
    pointers = {x.data_ptr(), w.data_ptr()}
    assert all(t.data_ptr() in pointers or t.numel() <= 2 * len(x) for t in saved)
    buffers.clear()
    loss.backward()
    assert len(buffers) == 1
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(x.grad, dx, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(w.grad, dw, rtol=2e-5, atol=2e-6)
