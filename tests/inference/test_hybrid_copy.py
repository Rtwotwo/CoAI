"""Fork mixed-dtype recurrent rows independently of visible attention indices.

https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/cache_utils.py
"""

import pytest
import torch

from coai.cache_utils import DecoderCache
from coai.generation.multimodal import MultimodalCache
from coai.inference.ragged_copy import copy_rectangles, source_rows, visible_lengths
from coai.inference.ragged_plan import plan_ragged


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("attention", [False, True])
@pytest.mark.parametrize("halo", [0, 3])
@pytest.mark.parametrize("side", ["left", "right"])
def test_copy_recurrent_branches_owns_final_planes(device, attention, halo, side):
    # Non-contiguous recurrent inputs allow a silent stride or dimension
    # error to be distinguished from an incorrect source-lane selection.
    unit = 2 * 2 * 5 * 2 if attention else 0
    fixed = 4 * 3 * 5 * 7 + 2 * 11 * halo
    opts = dict(max_kv_bytes=1 << 20, bytes_per_token=unit, bytes_per_row=fixed)
    plan = plan_ragged([6, 3, 5], policy="padded", **opts)
    valid = torch.zeros((3, 10), device=device, dtype=torch.bool)
    for row, size in enumerate(plan.lengths):
        offset = 6 - size if side == "left" else 0
        valid[row, offset:offset + size] = True
    valid[:, 6:] = valid.new_tensor([[1, 0, 1, 1], [0, 0, 0, 0], [0, 1, 0, 0]])
    matrix = torch.arange(3 * 3 * 5 * 7, device=device, dtype=torch.float32).view(3, 3, 7, 5).transpose(2, 3)
    state = {"memory": matrix}
    if halo:
        state["conv"] = torch.arange(3 * 11 * halo, device=device, dtype=torch.float16).reshape(
            3, halo, 11).transpose(1, 2)
    layers = [state]
    if attention:
        keys = torch.arange(300, device=device, dtype=torch.float16).reshape(3, 2, 10, 5)
        layers.append({"key": keys, "value": -keys})
    source = MultimodalCache(DecoderCache(object(), 10, 3, tuple(layers)), valid,
                             torch.tensor([51, 12, 21], device=device))
    order = (1, 2, 0, 1)
    selected = source_rows(plan, (source,), side, order)
    sizes = visible_lengths(selected)
    assert sizes == (3, 6, 9, 3)
    destination = plan_ragged(sizes, max_batch_size=2, **opts)
    after = "left" if side == "right" else "right"
    children = copy_rectangles(selected, destination, after)
    assert sum(c.kv.nbytes for c in children) == destination.kv_bytes
    by_row = {}
    for group, child in zip(destination.groups, children, strict=True):
        for lane, index in enumerate(group.rows):
            original = order[index]
            by_row[index] = (child, lane)
            assert child.next_position[lane] == source.next_position[original]
            for name, value in state.items():
                actual = child.kv.layers[0][name]
                assert actual.dtype == value.dtype and actual.is_contiguous()
                assert actual.untyped_storage().data_ptr() != value.untyped_storage().data_ptr()
                assert torch.equal(actual[lane], value[original])
            if attention:
                for name, value in layers[1].items():
                    actual = child.kv.layers[1][name][lane]
                    assert torch.equal(actual[:, child.key_mask[lane]], value[original, :, valid[original]])
                    assert torch.count_nonzero(actual[:, ~child.key_mask[lane]]) == 0
    first, lane = by_row[0]
    twin, sibling = by_row[3]
    for name, tensor in state.items():
        expected = tensor[1].clone()
        first.kv.layers[0][name][lane].fill_(-42)
        assert torch.equal(twin.kv.layers[0][name][sibling], expected)
        assert torch.equal(tensor[1], expected)
