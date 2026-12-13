"""Numerical and cache invariants for the published attention mechanisms."""

from copy import deepcopy

import pytest
import torch

from coai import AutoModelForCausalLM, CoAIConfig
from coai.cache_utils import LayerCache
from coai.harness import verify_decoder
from coai.nn.attention import (
    CSA2Context, DeepSeekCSA2, GatedLatentAttention, KimiDeltaAttention,
    MiniMaxLightningAttention, MiniMaxSparseAttention2, QwenGatedDeltaNet,
    lightning_attention,
)
from coai.nn.attention.sparse import GroupCompressor, candidate_positions, msa2_block_scores

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def layer(pattern):
    """Exercise rectangular states, short tails and incomplete final blocks."""
    if pattern == "gdn":
        return QwenGatedDeltaNet(24, 6, key_heads=2, key_dim=5, value_dim=3, chunk_size=4)
    if pattern in ("kimi", "k3"):
        return KimiDeltaAttention(24, 3, chunk_size=4, lower_bound=-5.0 if pattern == "k3" else None,
                                  full_rank_gate=pattern == "k3")
    if pattern == "lightning":
        return MiniMaxLightningAttention(24, 3, layer_index=1, layers=4, block_size=5)
    if pattern == "mla":
        return GatedLatentAttention(24, 3, rank=5, shared_dim=3)
    if pattern == "msa2":
        return MiniMaxSparseAttention2(
            24, 3, block_size=4, pool_size=2, top_k=2, index_heads=2, rotary_dim=4,
        )
    return DeepSeekCSA2(24, 3, rank=7, window=3, rate=3, top_k=2, index_heads=2, rotary_dim=4)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pattern", ["kimi", "k3", "gdn", "lightning", "mla", "msa2", "csa2"])
def test_streamed_prefix_gradient_and_fork(device, pattern):
    torch.manual_seed(152)
    mixer = layer(pattern).to(device)
    inputs = torch.randn(2, 17, 24, device=device, requires_grad=True)
    full = mixer(inputs)
    grad = torch.autograd.grad(full[:, :9].sum(), inputs)[0]
    assert not grad[:, 9:].count_nonzero()
    assert grad[:, :9].isfinite().all() and grad[:, :9].count_nonzero()
    with torch.no_grad():
        previous, segments, sizes = {}, [], []
        start = 0
        for size in (1, 4, 2, 7, 3):
            snapshot = {k: v.clone() for k, v in previous.items()}
            cache = LayerCache(previous, start)
            segments.append(mixer(inputs[:, start:start + size], cache))
            for name, data in previous.items():
                torch.testing.assert_close(snapshot[name], data)
            previous = cache.current
            sizes.append(sum(v.numel() for v in previous.values()))
            start += size
        torch.testing.assert_close(torch.cat(segments, 1), full, atol=3e-5, rtol=2e-5)
        if pattern in ("kimi", "k3", "gdn", "lightning"):
            assert len(set(sizes)) == 1
        if pattern == "gdn":
            assert previous["memory"].shape == (2, 6, 5, 3)
        if pattern == "mla":
            assert previous["latent"].shape == (2, 17, 8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pattern", ["kimi", "k3", "gdn"])
def test_parallel_innovations_match_token_recurrence(device, pattern):
    torch.manual_seed(8)
    model = layer(pattern).to(device)
    reference = deepcopy(model)
    reference.chunk_size = 0
    x = torch.randn(2, 13, 24, device=device, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    left, right = LayerCache({}, 0), LayerCache({}, 0)
    a, b = model(x, left), reference(y, right)
    torch.testing.assert_close(a, b, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(left.current["memory"], right.current["memory"], atol=2e-5, rtol=1e-5)
    cotangent = torch.randn_like(a)
    for tensor, cache in ((a, left), (b, right)):
        ((tensor * cotangent).sum() + cache.current["memory"].square().mean()).backward()
    torch.testing.assert_close(x.grad, y.grad, atol=5e-5, rtol=4e-5)
    for p, q in zip(model.parameters(), reference.parameters()):
        assert p.grad is not None
        torch.testing.assert_close(p.grad, q.grad, atol=2e-4, rtol=1e-4)


@pytest.mark.parametrize("width", [1, 4, 17])
def test_lightning_explicit_discounted_outer_products(width):
    torch.manual_seed(132)
    q, k = torch.randn(2, 2, 11, 3, 5)
    v = torch.randn(2, 11, 3, 4)
    rate = torch.tensor([0.0, 0.02, 2.0], requires_grad=True)
    initial = torch.randn(2, 3, 5, 4, requires_grad=True)
    actual, memory = lightning_attention(q, k, v, rate, initial, block_size=width)
    state = initial
    expected = []
    for t in range(q.size(1)):
        state = state * (-rate[:, None, None]).exp() + k[:, t, :, :, None] * v[:, t, :, None, :]
        expected.append(torch.einsum("bhk,bhkv->bhv", q[:, t], state))
    reference = torch.stack(expected, 1)
    torch.testing.assert_close(actual, reference, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(memory, state)
    for grad, target in zip(torch.autograd.grad(actual.sum(), (rate, initial)),
                            torch.autograd.grad(reference.sum(), (rate, initial))):
        torch.testing.assert_close(grad, target, atol=2e-4, rtol=1e-5)


def test_bounded_decay_and_qwen_group_checks():
    layer = KimiDeltaAttention(16, 4, lower_bound=-5)
    x = torch.randn(2, 9, 16)
    decay = layer.log_retention(x)
    assert decay.shape == (2, 9, 4, 4)
    assert decay.max() <= 0 and decay.min() >= -5
    with pytest.raises(ValueError):
        QwenGatedDeltaNet(16, 4, key_heads=3)
    with pytest.raises(ValueError):
        KimiDeltaAttention(16, 4, lower_bound=0)
    with pytest.raises(ValueError):
        layer(x, LayerCache({}, 5))


def test_msa2_max_across_index_heads_and_pools():
    q = torch.randn(3, 2, 7, 4)
    k = torch.randn(3, 15, 4)
    actual = msa2_block_scores(q, k, 3)
    expected = torch.stack([
        torch.einsum("bhtd,bkd->bhtk", q, block).amax((1, 3)) / 2
        for block in k.split(3, dim=1)
    ], -1)
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError):
        msa2_block_scores(q, k[:, :-1], 3)


@pytest.mark.parametrize("rate", [1, 2, 5])
def test_compressor_remainder_and_group_reference(rate):
    compressor = GroupCompressor(8, 5, rate)
    x = torch.randn(2, 13, 8)
    ref = []
    for step in range(0, 14 - rate, rate):
        rows = x[:, step:step + rate]
        values = compressor.wkv(rows)
        weights = compressor.wgate(rows).softmax(1) if rate > 1 else torch.ones_like(values)
        ref.append(compressor.norm((values * weights).sum(1)))
    expected = torch.stack(ref, 1)
    previous, outputs = {}, []
    for i in range(13):
        cache = LayerCache(previous, i)
        outputs.append(compressor(x[:, i:i + 1], cache))
        previous = cache.current
        if rate > 1:
            assert previous["pending"].size(1) == (i + 1) % rate
    torch.testing.assert_close(torch.cat(outputs, 1), expected)


def test_csa2_partial_newest_block_is_mandatory_and_ties_are_stable():
    scores = torch.tensor([[7., 3., 7., 0., -9.], [-1., 0., 4., 0., -9.]])
    assert candidate_positions(scores, 2, 2).tolist() == [[0, 1, 4], [2, 3, 4]]
    assert candidate_positions(scores, 2, 1).tolist() == [[4], [4]]
    assert candidate_positions(scores[:, :0], 2, 1).shape == (2, 0)


def test_csa2_shared_memory_and_refinement():
    cfg = dict(dim=12, heads=2, rank=4, rotary_dim=2, rate=2, top_k=2, window=3,
               index_heads=2, candidate_blocks=2, candidate_block_size=2)
    x = torch.randn(2, 19, 12)
    source = DeepSeekCSA2(**cfg)
    refine = DeepSeekCSA2(**cfg, role="refine")
    follower = DeepSeekCSA2(**cfg, role="reuse")
    context = CSA2Context()
    losses = []
    with pytest.raises(ValueError):
        follower(x, context=context)
    source(x, context=context, index_losses=losses)
    first = context.history
    second_cache, last_cache = LayerCache({}, 0), LayerCache({}, 0)
    refine(x, second_cache, context=context, index_losses=losses)
    assert context.history.memory is first.memory and context.history.keys is first.keys
    for t, (chosen, allowed) in enumerate(zip(context.history.selected, first.candidates)):
        assert (chosen < (t + 1) // 2).all()
        assert (chosen[:, :, None] == allowed[:, None, :]).any(-1).all()
    output = follower(x, last_cache, context=context)
    assert second_cache.current.keys() == last_cache.current.keys() == {"local"}
    (output.square().mean() + torch.stack(losses).mean()).backward()
    for param in (source.compressor.wkv.weight, source.index_key.weight,
                  source.index_query.weight, refine.index_query.weight):
        assert param.grad.isfinite().all() and param.grad.count_nonzero()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("patterns", [
    ("csa2", "csa2_refine", "csa2_reuse"),
    ("kimi_linear", "kimi_k3", "gated_mla", "qwen_gdn", "lightning", "msa2"),
])
def test_decoder_restore_chunking_and_forks(patterns, device, tmp_path):
    torch.manual_seed(47)
    cfg = CoAIConfig(
        61, dim=24, heads=3, layers=len(patterns), hidden_dim=48, patterns=patterns,
        compression_rate=2, candidate_blocks=2, candidate_block_size=2,
        index_heads=2, window=4, top_k=2, linear_key_heads=1, delta_chunk_size=4,
        block_size=4, latent_rank=5, rotary_dim=4, depth_steps=2,
    )
    model = AutoModelForCausalLM.from_config(cfg).to(device)
    tokens = torch.randint(61, (2, 17), device=device)
    model.loss(tokens, index_coef=0.1).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    model.save_pretrained(tmp_path)
    restored = AutoModelForCausalLM.from_pretrained(tmp_path).to(device)
    assert restored.config == cfg
    verify_decoder(restored, tokens, oracle=model, chunk_sizes=(1, 3, 8))


def test_csa2_schedule_requires_preceding_source():
    for suffix in ("refine", "reuse"):
        with pytest.raises(ValueError):
            CoAIConfig(17, patterns=("dense", "csa2_" + suffix))
