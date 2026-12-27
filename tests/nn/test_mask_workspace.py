"""Test physical alignment and allocation shapes of decoder visibility masks.

https://github.com/pytorch/pytorch/blob/v2.5.1/torch/nn/attention/bias.py
https://huggingface.co/docs/transformers/model_doc/paligemma
"""

from importlib import import_module

import pytest
import torch
from torch.overrides import TorchFunctionMode

from coai.models.vision_language.paligemma import prefix_lm_mask
from coai.nn.rotary_decoder import decoder_mask


FAMILIES = ("deepseek_v3", "gemma", "gemma2", "glm4", "kimi_k2", "llama", "mistral", "mixtral", "qwen2", "qwen3")


class _Workspace(TorchFunctionMode):
    """Record only tensor geometry. Retaining results would distort storage lifetimes."""

    def __init__(self):
        self.non_bool_matrices = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        if (isinstance(output, torch.Tensor) and output.ndim >= 2
                and min(output.shape[-2:]) > 1 and output.dtype != torch.bool):
            self.non_bool_matrices.append((func.__name__, tuple(output.shape), output.dtype))
        return output


def _oracle(valid, rows, window, prefix=None):
    """Enumerate permitted physical key indices without using the production comparison."""
    batch, columns = valid.shape
    expected = torch.zeros(batch, 1, rows, columns, dtype=torch.bool)
    for row, end in enumerate(range(columns - rows + 1, columns + 1)):
        start = 0 if window is None else max(0, end - window)
        expected[:, 0, row, start:end] = True
    if prefix is not None:
        expected |= prefix[:, None, None]
    return expected & valid[:, None, None]


@pytest.mark.parametrize("family", ("shared", *FAMILIES))
def test_generated_masks_keep_integer_workspace_linear(family):
    mask = decoder_mask if family == "shared" else import_module(
        f"coai.models.language.{family}.modeling_{family}"
    ).decoder_mask
    # A local cache can retain a shorter suffix than the visibility history.
    valid = torch.arange(38).reshape(2, 19) % 5 != 2
    saved = valid.clone()
    for rows in (1, 7, 13):
        for window in (None, 1, 5, 13, 21):
            with _Workspace() as workspace:
                actual = mask(rows, 13, valid.device, window, valid)
            assert not workspace.non_bool_matrices
            assert torch.equal(actual, _oracle(valid[:, -13:], rows, window))
    assert torch.equal(valid, saved)


@pytest.mark.parametrize("rows", (1, 3, 11))
@pytest.mark.parametrize("window", (None, 1, 4, 11, 15))
def test_prefix_is_bidirectional_even_outside_the_answer_window(rows, window):
    valid = torch.arange(22).reshape(2, 11) % 4 != 0
    prefix = torch.arange(11)[None] < torch.tensor([[5], [8]])
    with _Workspace() as workspace:
        actual = prefix_lm_mask(valid, prefix, rows, window=window)
    assert not workspace.non_bool_matrices
    assert torch.equal(actual, _oracle(valid, rows, window, prefix))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA allocator regression")
@pytest.mark.parametrize("window", (None, 257))
def test_cuda_workspace_includes_no_pairwise_long_buffer(window):
    """Include live output, padding broadcast and temporary booleans in the peak."""
    rows, columns = 2048, 4096
    valid = torch.ones(2, columns, device="cuda", dtype=torch.bool)
    valid[:, ::17] = False
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = decoder_mask(rows, columns, valid.device, window, valid)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - baseline
    # One int64 grid alone would cost 8 bytes per pair. Allow five for
    # the two output rows, intermediate booleans and allocator rounding.
    assert result.nbytes <= extra < 5 * rows * columns
    assert torch.equal(result[:, :, -1:], decoder_mask(1, columns, valid.device, window, valid))
