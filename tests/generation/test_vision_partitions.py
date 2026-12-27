"""Compare encoder partitions to an exhaustive oracle on short ragged batches."""

from dataclasses import FrozenInstanceError
from fractions import Fraction
import random
from types import SimpleNamespace

import pytest
import torch

from coai.generation.vision_budget import VisionBudget
from coai.inference import VisionWorkInfo


def _config(family, patch=4):
    return SimpleNamespace(model_type=family, vision_config=SimpleNamespace(patch_size=patch))


def _item(h, w, dtype=torch.float32):
    # Source spans can be noncontiguous crops of a private queue canvas.
    return SimpleNamespace(pixels=torch.empty((3, h, w + 4), dtype=dtype)[:, :, :w], mask=None)


def _oracle(shapes, budget):
    """Enumerate every split, computing padded sizes without scheduler helpers."""
    n = len(shapes)
    fifo = list(range(n))
    sorted_ids = sorted(fifo, key=lambda i: (Fraction(*shapes[i]), shapes[i][0] * shapes[i][1]))
    candidates = []
    for order_id, order in enumerate((fifo, sorted_ids)):
        for cuts in range(1 << (n - 1)):
            stops = [0, *(i + 1 for i in range(n - 1) if cuts & (1 << i)), n]
            groups = tuple(tuple(order[a:b]) for a, b in zip(stops, stops[1:]))
            size = patches = 0
            for group in groups:
                h, w = (max(shapes[i][axis] for i in group) for axis in (0, 1))
                payload = len(group) * 12 * h * w
                count = len(group) * (h // 4) * (w // 4)
                if (len(group) > budget.max_images or payload > budget.max_bytes
                        or count > budget.max_patches):
                    break
                size += payload
                patches += count
            else:
                # Original order wins ties across orderings. In one order,
                # prefer a longer first call on equal total work.
                score = len(groups), size, patches, order_id, tuple(-len(g) for g in groups)
                candidates.append((score, groups))
    return min(candidates)


@pytest.mark.parametrize("seed", range(4))
def test_every_cut_of_two_candidate_orders(seed):
    rng = random.Random(seed)
    for length in range(1, 8):
        for _ in range(8):
            shapes = [(4 * rng.randint(1, 8), 4 * rng.randint(1, 8)) for _ in range(length)]
            largest = max(h * w for h, w in shapes)
            budget = VisionBudget(rng.randint(1, 6), largest * rng.randint(12, 48),
                                  largest // 16 * rng.randint(1, 4))
            score, groups = _oracle(shapes, budget)
            calls = budget.plan(_config("mistral3"), [_item(*shape) for shape in shapes])
            assert tuple(c.indices for c in calls) == groups
            raw = sum(h * w for h, w in shapes)
            work = VisionWorkInfo()
            for call in calls:
                work = work.record(call)
            assert (work.batches, work.input_bytes, work.patches) == score[:3]
            assert work.input_bytes - work.padding_bytes == raw * 12
            assert work.patches - work.padding_patches == raw // 16
            assert work.images == length and work.peak_images <= budget.max_images
            assert work.peak_input_bytes <= budget.max_bytes and work.peak_patches <= budget.max_patches


def test_dtype_buckets_and_serial_replay_preserve_first_seen_order():
    units = [_item(8, 32), _item(32, 8, torch.float16), _item(32, 8), _item(8, 32)]
    budget = VisionBudget(2)
    config = _config("mistral3")
    assert budget.plan(config, []) == ()
    first, second, third = budget.plan(config, units)
    assert (first.indices, second.indices, third.indices) == ((0, 2), (3,), (1,))
    assert (first.input_bytes, first.padding_bytes) == (24576, 18432)
    assert second.input_bytes == 2 * third.input_bytes == 3072
    assert [c.indices for c in budget.plan(config, units, serial=True)] == [(0,), (2,), (3,), (1,)]
    initial = VisionWorkInfo()
    recorded = initial.record(first)
    assert initial.images == 0 and recorded.images == 2
    with pytest.raises(FrozenInstanceError):
        recorded.images = 4


def test_additive_native_inputs_and_partial_boundary_patches():
    masked = _item(512, 512)
    masked.mask = torch.ones(512, 512, dtype=torch.bool)
    unit = VisionBudget(8).check(_config("idefics3", 14), masked, 0)
    assert (unit.input_bytes, unit.patches) == (13 * 512**2, 36**2)
    crops = SimpleNamespace(pixels=torch.empty(5, 3, 16, 16), mask=None)
    unit = VisionBudget(8).check(_config("llava_next"), crops, 0)
    assert (unit.input_bytes, unit.patches) == (5 * 12 * 16**2, 5 * 16)
    tiles = SimpleNamespace(pixels=torch.empty(1, 3, 16, 24), mask=None)
    assert VisionBudget(8).check(_config("internvl", (4, 8)), tiles, 0).patches == 12
    rows = [SimpleNamespace(pixels=torch.empty(n, 96), mask=None) for n in (8, 12, 4, 16)]
    one, two = VisionBudget(5, max_patches=20).plan(_config("qwen3_vl"), rows)
    assert (one.indices, two.indices) == ((0, 1), (2, 3))
    assert one.patches == two.patches == 20
    assert one.input_bytes == two.input_bytes == 20 * 96 * 4
