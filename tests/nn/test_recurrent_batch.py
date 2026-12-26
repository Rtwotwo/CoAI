"""Check packed delta execution against independently compacted requests.

The recurrence under test follows https://arxiv.org/abs/2412.06464.
"""

import copy

import pytest
import torch

from coai import Qwen3_5Config, Qwen3_5ForConditionalGeneration
from coai.cache_utils import LayerCache
from coai.models.language.qwen3_5.modeling_qwen3_5 import Qwen3_5LinearAttention
from coai.nn.attention.linear import RecurrentBatch


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def slow_step(mixer, states, valid, previous, offset):
    """One independent scan per request, never feeding masked activations."""
    output, caches = [], []
    for i in range(len(states)):
        row = states[i:i + 1]
        indices = valid[i].nonzero(as_tuple=True)[0]
        old = {key: value[i:i + 1] for key, value in previous.items()}
        if indices.numel():
            cache = LayerCache(old, offset)
            active = mixer(row.index_select(1, indices), cache)
            output.append(torch.zeros_like(row).index_copy(1, indices, active))
            caches.append(cache.current)
        else:
            output.append(row * 0)
            caches.append(old if offset else mixer._empty_row(row))
    return torch.cat(output), {key: torch.cat([x[key] for x in caches]) for key in caches[0]}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("with_prefix", [False, True])
@pytest.mark.parametrize("chunk_size", [0, 4])
def test_packed_matches_independent_recurrence_and_gradients(device, with_prefix, chunk_size):
    torch.manual_seed(189)
    mixer = Qwen3_5LinearAttention(Qwen3_5Config().text_config).to(device)
    mixer.chunk_size = chunk_size
    reference = copy.deepcopy(mixer)
    mask = torch.tensor([
        [0, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 1, 0, 0, 0],
        [0, 1, 0, 0, 1, 0, 0],
        [1, 0, 0, 0, 0, 0, 1],
    ], dtype=torch.bool, device=device)
    x = torch.randn(*mask.shape, 64, device=device, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    offset = 5 if with_prefix else 0
    previous = {}
    if offset:
        previous = {
            key: torch.randn_like(value, requires_grad=True)
            for key, value in mixer._empty_row(x, len(x)).items()
        }
    other = {k: v.detach().clone().requires_grad_() for k, v in previous.items()}
    plan = RecurrentBatch.from_mask(mask)
    calls = []
    handle = mixer.register_forward_hook(lambda _, args, result: calls.append(args[0].shape[:2]))
    packed, state = plan.run(
        mixer, x, previous=previous, offset=offset, use_cache=True, empty_state=mixer._empty_row,
    )
    handle.remove()
    assert calls == [(2, 4), (2, 2)]
    expected, history = slow_step(reference, y, mask, other, offset)
    torch.testing.assert_close(packed, expected, atol=3e-6, rtol=3e-5)
    for key in state:
        torch.testing.assert_close(state[key], history[key], atol=4e-6, rtol=4e-5)
        if offset:
            assert torch.equal(state[key][1], previous[key][1])
    probe = torch.randn_like(packed)
    for result, cache in ((packed, state), (expected, history)):
        ((result * probe).sum() + sum(t.sum() for t in cache.values())).backward()
    for a, b in zip((x, *previous.values(), *mixer.parameters()), (y, *other.values(), *reference.parameters())):
        torch.testing.assert_close(a.grad, b.grad, atol=5e-5, rtol=3e-4)
    assert torch.count_nonzero(x.grad[~mask]) == 0


@pytest.mark.parametrize("visible", [True, False])
def test_uniform_mask_preserves_the_state_contract(visible):
    mixer = Qwen3_5LinearAttention(Qwen3_5Config().text_config)
    x = torch.randn(3, 7, 64, requires_grad=True)
    plan = RecurrentBatch.from_mask(torch.full((3, 7), visible))
    out, cache = plan.run(mixer, x, previous={}, offset=0, use_cache=True, empty_state=mixer._empty_row)
    assert plan.dense == visible and out.shape == x.shape
    assert cache["memory"].shape[0] == cache["conv"].shape[0] == 3
    out.sum().backward()
    if not visible:
        assert not out.any() and not x.grad.any()
        assert all(not tensor.any() for tensor in cache.values())
    else:
        torch.testing.assert_close(out, mixer(x))


def test_one_layout_for_all_hybrid_layers_and_checkpoint_backward(monkeypatch):
    original = RecurrentBatch.from_mask
    seen = []

    def record(mask):
        seen.append(mask.clone())
        return original(mask)

    monkeypatch.setattr(RecurrentBatch, "from_mask", staticmethod(record))
    model = Qwen3_5ForConditionalGeneration(Qwen3_5Config(gradient_checkpointing=True))
    ids = torch.tensor([[4, 5, 2, 3], [0, 9, 0, 7]])
    model(ids, attention_mask=ids.ne(0)).sum().backward()
    assert len(seen) == 1
    torch.testing.assert_close(seen[0], ids.ne(0))


def test_invalid_visibility_and_stale_dimensions():
    with pytest.raises(ValueError):
        RecurrentBatch.from_mask(torch.ones(2, 3))
    plan = RecurrentBatch.from_mask(torch.ones(3, 4, dtype=torch.bool))
    with pytest.raises(ValueError, match="layout"):
        plan.run(None, torch.rand(3, 5, 6), previous={}, offset=0, use_cache=False, empty_state=None)
