"""Validate packed source offsets before writing any physical page."""

import pytest
import torch

from coai.ops.attn.paged_scatter import scatter_prompt_pages


BACKENDS = ["torch"] + (["cuda"] if torch.cuda.is_available() and not torch.version.hip else [])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
def test_unaligned_sources_skip_borrowed_spans_and_padding(backend, dtype):
    device = "cuda" if backend == "cuda" else "cpu"
    arena = torch.full((4, 24, 2, 5), -1., device=device, dtype=dtype)
    buf = torch.arange(4 * 19 * 2 * 5, device=device).view(4, 19, 2, 5).to(dtype)
    planes = tuple(x.transpose(0, 1)[None] for x in buf.unbind())
    expected = arena.clone()
    for dst, start, length in ((18, 2, 3), (3, 5, 2), (15, 10, 1), (6, 15, 2)):
        expected[:, dst:dst + length] = buf[:, start:start + length]
    scatter_prompt_pages(arena, planes, 3, (5, 1, 5), ((6, 1), (5,), (-1, 2)),
                         source_offsets=(2, 10, 12), backend=backend)
    torch.testing.assert_close(arena, expected, atol=0, rtol=0)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("offsets", [(-1, 3), (0, 2), (3, 0), (2, 8), (False, 3), (0, 3.), (0,), [0, 3]])
def test_rejected_offset_cannot_mutate_storage(backend, offsets):
    device = "cuda" if backend == "cuda" else "cpu"
    arena = torch.zeros(2, 12, 1, 4, device=device)
    x = torch.ones(1, 1, 9, 4, device=device)
    with pytest.raises(ValueError, match="packed"):
        scatter_prompt_pages(arena, (x, x), 3, (3, 2), ((0,), (1,)), source_offsets=offsets, backend=backend)
    assert not arena.count_nonzero()
