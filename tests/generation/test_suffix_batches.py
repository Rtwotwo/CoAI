"""Cross-request scheduling, compact KV restoration and eviction safety."""

import itertools

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, AyaVisionProcessor
from coai.generation import MultimodalPrefixCache, SuffixBatchConfig, plan_suffix_batches
from coai.harness import MultimodalHarness


def _model(family="cohere2", *, window=5, context=128, device="cpu", backend="sdpa"):
    text = AutoConfig.for_model(family, sliding_window=window, query_chunk_size=4,
                                max_position_embeddings=context)
    config = AutoConfig.for_model("aya_vision", text_config=text, attention_backend=backend)
    model = AutoModelForImageTextToText.from_config(config).eval().to(device)
    return model, AyaVisionProcessor(config)


def _suite(pack, device="cpu"):
    a, b, c = torch.randn(3, 3, 16, 16, device=device)
    root = pack([[[1, 2], a, b, [4, 5]], [[3], b, [11, 12]]])
    prompt = pack([
        [[1, 2], a, b, [4, 5]], [[3], b, [11, 12, 13, 14, 15, 16]],
        [[6], c, [7, 8]], [[1, 2], a, c, [7, 8]], [[1, 2, 13, 17, 19]],
    ])
    return root, prompt


def _schedule_cost(plan):
    return len(plan.groups), sum(g.attention_cells for g in plan.groups), plan.padding_tokens


def _exhaustive(lengths, matches, context, config):
    work = sorted((n - m, m, i) for i, (n, m) in enumerate(zip(lengths, matches)) if n > m)
    for split in itertools.product((False, True), repeat=len(work) - 1):
        stops = [0] + [i + 1 for i, yes in enumerate(split) if yes] + [len(work)]
        cells = padding = 0
        for start, end in zip(stops, stops[1:]):
            group = work[start:end]
            width = max(q for q, _, _ in group)
            extent = width + max(p for _, p, _ in group)
            slots = len(group) * width
            waste = slots - sum(q for q, _, _ in group)
            if (extent > context or slots > config.max_forward_tokens or len(group) > config.max_rows
                    or waste / slots > config.max_padding_fraction):
                break
            cells += extent * slots
            padding += waste
        else:
            yield len(stops) - 1, cells, padding


@pytest.mark.parametrize("limit", [9, 23, 57])
@pytest.mark.parametrize("fraction", [0., 0.2, 0.8])
def test_partition_matches_enumeration(limit, fraction):
    lengths = [15, 12, 12, 3, 9, 9, 10, 4]
    matches = [13, 5, 12, 0, 5, 0, 8, 1]
    config = SuffixBatchConfig(max_forward_tokens=limit, max_rows=4, max_padding_fraction=fraction)
    plan = plan_suffix_batches(lengths, matches, context=16, config=config)
    assert plan.hits == (2,)
    assert _schedule_cost(plan) == min(_exhaustive(lengths, matches, 16, config))
    assert plan.forward_tokens - plan.padding_tokens == sum(lengths) - sum(matches)
    assert sorted(i for g in plan.groups for i in g.rows) == [0, 1, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("kwargs", [
    {"max_rows": True}, {"max_forward_tokens": False}, {"max_padding_fraction": float("nan")},
    {"max_forward_tokens": 0}, {"max_padding_fraction": 1.}, {"max_rows": -1},
])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        SuffixBatchConfig(**kwargs)


@torch.no_grad()
def _check(model, prompt, result, *, tol=1e-5):
    expected = model.model.inspect(**prompt, use_cache=True)
    cache, target = result.cache, expected.past_key_values
    torch.testing.assert_close(result.logits, model.lm_head(expected.last_hidden_state[:, -1]), atol=tol, rtol=tol)
    assert torch.equal(cache.next_position, target.next_position)
    assert torch.equal(cache.key_mask, target.key_mask)
    assert cache.nbytes == target.nbytes
    live_bytes = {}
    for layer, baseline in zip(cache.kv.layers, target.kv.layers, strict=True):
        for name, tensor in layer.items():
            valid = cache.key_mask[:, None, cache.length - tensor.size(2):, None]
            torch.testing.assert_close(tensor.masked_fill(~valid, 0), baseline[name].masked_fill(~valid, 0),
                                       atol=tol, rtol=tol)
            storage = tensor.untyped_storage()
            live_bytes[storage.data_ptr()] = storage.nbytes()
    # A logically small window view must not pin the complete tree allocation.
    assert sum(live_bytes.values()) == cache.kv.nbytes
    tokens = torch.randint(3, 120, (len(result.logits), 7), device=result.logits.device)
    if cache.length + tokens.size(1) <= model.config.max_position_embeddings:
        actual, _ = model.decode(tokens, cache)
        reference, _ = model.decode(tokens, target)
        torch.testing.assert_close(actual, reference, atol=tol, rtol=tol)


@pytest.mark.parametrize("family,window", [("cohere", 7), ("cohere2", 1), ("cohere2", 5), ("cohere2", 32)])
@pytest.mark.parametrize("packed,coalesce", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("prefix_bytes", [None, 1024])
def test_shared_crop_misses_and_direct_hot_reads(family, window, packed, coalesce, prefix_bytes):
    torch.manual_seed(101)
    model, pack = _model(family, window=window)
    root, prompt = _suite(pack)
    tree = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 18,
                                 block_size=2, packed_kv=packed, coalesce_kv=coalesce)
    tree.prefill(root, namespace="one")
    calls, crops = [], []
    hooks = [
        model.model.language_model.layers[0].register_forward_pre_hook(
            lambda _, args: calls.append(tuple(args[0].shape[:2]))),
        model.model.vision_tower.register_forward_pre_hook(lambda _, args: crops.append(len(args[0]))),
    ]
    options = SuffixBatchConfig(max_padding_fraction=0.7, max_prefix_kv_bytes=prefix_bytes)
    try:
        partial = tree.prefill(prompt, namespace="one", suffix_batch=options)
        assert partial.usage.matched_tokens == (12, 7, 0, 6, 2)
        assert partial.usage.matched_images == (2, 1, 0, 1, 0)
        assert partial.usage.projected_misses == partial.usage.coalesced_images == 1
        assert partial.suffix_plan.hits == (0,)
        assert partial.suffix_plan.forward_tokens == 28
        assert partial.suffix_plan.padding_tokens == 8
        hot = tree.prefill(prompt, namespace="one", suffix_batch=SuffixBatchConfig(max_forward_tokens=1))
        assert hot.usage.computed_tokens == hot.suffix_plan.forward_tokens == 0
        assert hot.usage.matched_images == (2, 1, 1, 2, 0)
        assert calls == [(4, 7)] and crops == [1]
    finally:
        for hook in hooks:
            hook.remove()
    _check(model, prompt, partial)
    _check(model, prompt, hot)
    hot.cache.kv.layers[-1]["key"].zero_()
    fresh = tree.prefill(prompt, namespace="one", suffix_batch=options)
    _check(model, prompt, fresh)


@pytest.mark.parametrize("feature_bytes", [0, 1, 1 << 18])
def test_duplicate_requests_and_changed_context(feature_bytes):
    torch.manual_seed(89)
    model, pack = _model()
    tree = MultimodalPrefixCache(model, max_bytes=1 << 18, max_feature_bytes=feature_bytes, block_size=2)
    image = torch.randn(3, 16, 16)
    prompt = pack([[[1], image, [4, 5]], [[1], image, [4, 5]], [[1], image, [9, 7]]])
    config = SuffixBatchConfig()
    output = tree.prefill(prompt, namespace="one", suffix_batch=config)
    assert output.usage.matched_tokens == (0, 0, 0)
    assert output.usage.projected_misses == 1 and output.usage.coalesced_images == 2
    assert tree.info().blocks == 4
    _check(model, prompt, output)
    edited = pack([[[3], image, [4, 5]]])
    changed = tree.prefill(edited, namespace="one", suffix_batch=config)
    assert changed.usage.matched_tokens == (0,)
    assert changed.usage.projected_hits == int(feature_bytes > 1)
    _check(model, edited, changed)
    result = tree.prefill(edited, namespace="two", suffix_batch=config)
    assert result.usage.matched_tokens == (0,) and result.usage.projected_hits == 0
    with torch.no_grad():
        model.embedding.weight.add_(0.01)
    again = tree.prefill(edited, namespace="one", suffix_batch=config)
    assert again.usage.matched_tokens == (0,) and again.usage.projected_hits == 0
    assert tree.info().invalidations == 1
    _check(model, edited, again)


@pytest.mark.parametrize("coalesce", [False, True])
@pytest.mark.parametrize("prefix_bytes", [None, 1024])
def test_grouped_lookups_survive_partial_span_eviction(coalesce, prefix_bytes):
    model, pack = _model(backend="eager")
    # Each two-token edge owns 1024 bytes of KV plus a 128-byte final state.
    # A new two-token cold row evicts the last edge of the warm row before
    # the second group reads it. The stale parent must never be reinserted.
    tree = MultimodalPrefixCache(model, max_bytes=3 * 1152, block_size=2, coalesce_kv=coalesce)
    root = pack([[[1, 2, 3, 4, 5, 6]]])
    tree.prefill(root, namespace="e")
    assert tree.info().blocks == 3
    prompt = pack([[[40, 41]], [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]])
    out = tree.prefill(prompt, namespace="e", suffix_batch=SuffixBatchConfig(max_rows=1, max_prefix_kv_bytes=prefix_bytes))
    assert out.usage.matched_tokens == (0, 6) and tree.info().evictions == 1
    assert tree.info().tensor_bytes <= tree.info().max_bytes
    _check(model, prompt, out)
    follow = tree.prefill(root, namespace="e")
    assert follow.usage.matched_tokens == (4,)
    _check(model, root, follow)


def test_limits_protect_context_and_skip_hits():
    model, pack = _model(context=12)
    tree = MultimodalPrefixCache(model, max_bytes=1 << 18, block_size=2)
    root = pack([[[1] * 10]])
    tree.prefill(root, namespace="e")
    prompt = pack([[[1] * 12], [[4] * 8]])
    options = SuffixBatchConfig(max_padding_fraction=0.9)
    result = tree.prefill(prompt, namespace="e", suffix_batch=options)
    assert len(result.suffix_plan.groups) == 2
    _check(model, prompt, result)
    with pytest.raises(ValueError, match="exceeding"):
        tree.prefill(prompt, namespace="new", suffix_batch=SuffixBatchConfig(max_forward_tokens=7))
    with pytest.raises(ValueError, match="only"):
        tree.prefill(root, namespace="e", suffix_batch=options, batch_dense=True)
    with pytest.raises(TypeError, match="SuffixBatchConfig"):
        tree.prefill(root, namespace="e", suffix_batch=True)


@pytest.mark.parametrize("prefix_bytes", [None, 1024])
def test_cached_branches_and_teacher_forced_scores(prefix_bytes):
    model, pack = _model()
    root, prompt = _suite(pack)
    tree = MultimodalPrefixCache(model, max_bytes=1 << 19, block_size=2)
    tree.prefill(root, namespace="e")
    harness = MultimodalHarness(model)
    config = SuffixBatchConfig(max_forward_tokens=12, max_prefix_kv_bytes=prefix_bytes)
    with pytest.raises(ValueError, match="prefix cache"):
        harness.prepare(prompt, suffix_batch=config)
    prefix = harness.prepare(prompt, prefix_cache=tree, namespace="e", suffix_batch=config)
    answers = torch.randint(3, 120, (5, 3, 7))
    lengths = torch.randint(1, 8, (5, 3))
    baseline = harness.teacher_force(prompt, answers, lengths)
    for shared in (True, False):
        scores = harness.score(prefix, answers, lengths, shared=shared)
        torch.testing.assert_close(scores.log_probs, baseline.log_probs, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("prefix_bytes", [None, 1024])
def test_cuda_stream_handoff_and_precision(dtype, prefix_bytes):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    model, pack = _model(device="cuda")
    model.to(dtype=dtype)
    tree = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=2, coalesce_kv=True,
                                 max_feature_bytes=1 << 17)
    root, prompt = _suite(pack, "cuda")
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    producer.wait_stream(torch.cuda.current_stream())
    consumer.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(producer):
        tree.prefill(root, namespace="cuda")
    with torch.cuda.stream(consumer):
        result = tree.prefill(prompt, namespace="cuda", suffix_batch=SuffixBatchConfig(max_prefix_kv_bytes=prefix_bytes))
        handoff = result.handoff()
        tree.clear()
    tolerance = {torch.float32: 1e-5, torch.float16: 0.003, torch.bfloat16: 0.02}[dtype]
    _check(model, prompt, handoff.acquire(), tol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("capacity", [1, 3072, 6144, 65536])
def test_staging_preserves_scalar_keys(dtype, capacity):
    model, pack = _model()
    _, prompt = _suite(pack)
    prompt["pixel_values"] = prompt["pixel_values"].transpose(-1, -2).to(dtype)
    scalar, _ = model.plan_prefix(prompt, 2)
    staged, _ = model.plan_staged_prefix(prompt, 2, capacity)
    expected = [[b.identity for b in row.blocks] for row in scalar]
    assert expected == [[b.identity for b in row.blocks] for row in staged]
    tree = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16,
                                 block_size=2, media_staging_bytes=capacity, coalesce_kv=True)
    options = SuffixBatchConfig()
    tree.prefill(prompt, namespace="staged", suffix_batch=options)
    cached = tree.prefill(prompt, namespace="staged", suffix_batch=options)
    assert cached.usage.computed_tokens == 0
    prompt["pixel_values"][0, 0, 0, 0] += 1.
    edited = tree.prefill(prompt, namespace="staged", suffix_batch=options)
    assert edited.usage.matched_tokens[0] == 2 and edited.usage.projected_misses == 1
    _check(model, prompt, edited)


def test_stage_transfer_bound(monkeypatch):
    pytest.importorskip("numpy")
    from coai.generation.prefix import media

    model, pack = _model()
    _, prompt = _suite(pack)
    sizes = []
    original = media._stage

    def count(tensor):
        sizes.append(tensor.numel() * tensor.element_size())
        return original(tensor)

    monkeypatch.setattr(media, "_stage", count)
    model.plan_staged_prefix(prompt, 2, 6144)
    assert sizes == [6144, 6144, 6144]


@pytest.mark.parametrize("packed,coalesce", [(True, True), (True, False), (False, False)])
def test_streamed_siblings_share_one_tile_and_publish_new_edges(packed, coalesce, monkeypatch):
    from coai.generation.prefix import suffix

    model, pack = _model()
    tree = MultimodalPrefixCache(model, max_bytes=1 << 18, block_size=2,
                                 packed_kv=packed, coalesce_kv=coalesce)
    tree.prefill(pack([[[1, 2, 3, 4]]]), namespace="x")
    prompt = pack([[[1, 2, 3, 4, 5, 6, 7, 8]], [[1, 2, 3, 4, 5, 6, 9, 10]],
                   [[1, 2, 3, 4, 5, 6, 9, 10]]])
    config = SuffixBatchConfig(max_prefix_kv_bytes=768)
    calls = []
    original = suffix._PrefixTiles.read

    def inspect(reader, start, stop):
        keys, values = original(reader, start, stop)
        storage = reader.buffer.untyped_storage()
        assert keys.untyped_storage().data_ptr() == values.untyped_storage().data_ptr() == storage.data_ptr()
        assert storage.nbytes() == 768 and stop - start <= 2
        calls.append((reader.layer, storage.data_ptr()))
        return keys, values

    def forbidden(*args):
        pytest.fail("Streamed partial hits must never pack the entire parent")

    monkeypatch.setattr(suffix, "_pack_history", forbidden)
    monkeypatch.setattr(suffix._PrefixTiles, "read", inspect)
    result = tree.prefill(prompt, namespace="x", suffix_batch=config)
    assert result.suffix_plan.prefix_workspace_bytes == 768
    assert result.usage.matched_tokens == (4, 4, 4)
    assert len({ptr for _, ptr in calls}) == 1
    assert {i for i, _ in calls} == set(range(4))
    _check(model, prompt, result)
    calls.clear()
    for batch in (prompt, pack([[[1, 2, 3, 4, 5, 6]]])):
        hit = tree.prefill(batch, namespace="x", suffix_batch=config)
        assert not calls and hit.usage.computed_tokens == hit.suffix_plan.prefix_workspace_bytes == 0
        _check(model, batch, hit)


@pytest.mark.parametrize("window", [1, 3])
def test_streamed_local_only_schedule(window):
    text = AutoConfig.for_model("cohere2", sliding_window=window, sliding_window_pattern=5)
    config = AutoConfig.for_model("aya_vision", text_config=text)
    model = AutoModelForImageTextToText.from_config(config).eval()
    pack = AyaVisionProcessor(config)
    tree = MultimodalPrefixCache(model, max_bytes=1 << 18, block_size=2)
    tree.prefill(pack([[[1, 2, 3, 4, 5, 6]]]), namespace="x")
    prompt = pack([[[1, 2, 3, 4, 5, 6, 7]]])
    budget = SuffixBatchConfig(max_prefix_kv_bytes=1 if window == 1 else 4096)
    result = tree.prefill(prompt, namespace="x", suffix_batch=budget)
    assert result.suffix_plan.prefix_workspace_bytes == 128 * (window - 1)
    _check(model, prompt, result)
