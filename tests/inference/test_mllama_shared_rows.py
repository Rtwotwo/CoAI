"""Check cross-row image KV reuse against full masks and independent rows."""

import json

import pytest
import torch

from coai.harness.kv.precision_replay import _fp32_math
from coai.harness.vlm.image_sharing import main
from coai.inference import MllamaImageCache
from coai.models import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.nn.attn.cross import expand_cross_heads, plan_shared_tiles


def test_occurrence_rank_preserves_repeated_images():
    plan = plan_shared_tiles([b"a", b"b", b"a", b"b", b"a"], [[2, 1, 2], [1, 2], []], 4)
    assert plan.width == 5
    assert plan.sources == ((0, 0, 2), (1, 2, 1), (2, 3, 2))
    assert plan.slots == ((0, 1, 4, 8, 9), (4, 5, 0, -1, -1), (-1,) * 5)


def test_plan_keeps_independent_rows_when_union_grows():
    assert plan_shared_tiles([b"a", b"b"], [[1], [1]], 4) is None
    assert plan_shared_tiles([b"a"], [[2]], 4) is None
    assert plan_shared_tiles([], [[], []], 4) is None


@pytest.mark.parametrize("keys, counts, limit", [
    ([b"a"], [[1], [1]], 4), ([b"a"], [[0]], 4), ([b"a"], [[5]], 4),
    ([], [], False), ([b"a", b"a"], [[1], [2]], 4),
])
def test_invalid_tile_plan(keys, counts, limit):
    with pytest.raises(ValueError):
        plan_shared_tiles(keys, counts, limit)


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_head_expansion_preserves_aliases_and_independent_leaf_gradients(groups):
    shared = torch.randn(1, 2, 7, 3).expand(5, -1, -1, -1)
    result = expand_cross_heads(shared, groups)
    assert result.stride(0) == 0
    torch.testing.assert_close(result, shared.repeat_interleave(groups, 1))
    leaf = shared.detach().requires_grad_()
    grad = torch.randn_like(result)
    got, = torch.autograd.grad(expand_cross_heads(leaf, groups), leaf, grad)
    expected, = torch.autograd.grad(leaf.repeat_interleave(groups, 1), leaf, grad)
    torch.testing.assert_close(got, expected)


def _model(device="cpu", compact=True):
    config = AutoConfig.for_model(
        "mllama", vision_config=dict(image_size=16, patch_size=4), compact_memory=compact,
    )
    model = AutoModelForImageTextToText.from_config(config).to(device).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "gate" in name and param.ndim == 1:
                param.fill_(0.5)
    return model


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"),
)])
@pytest.mark.parametrize("prepared", [False, True])
@torch.no_grad()
def test_mixed_row_order_duplicates_branching_and_release(device, prepared):
    with _fp32_math(torch.device(device)), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        model = _model(device)
        cache = MllamaImageCache(model, max_bytes=8 << 20, max_prepared_image_bytes=8 << 20, share_rows=True)
        a = torch.randn(3, 16, 32)
        b = torch.randn(3, 16, 16)

        def requests(left, right):
            return [[left, right, left, [7]], [right, [4], left, [5]], [right, [9]], [[2, 3]]]

        raw = requests(a, b)
        inputs = {k: v.to(device) for k, v in MllamaProcessor(model.config)(raw).items()}
        gold, reference = model.prefill(**inputs)
        handles = cache.prepare_images([a, b], namespace="test") if prepared else (a, b)
        rows = requests(*handles)
        explicit = cache.prepare(rows, namespace="test")
        masked, _ = model.prefill(**explicit)
        prediction, state = cache.prefill(rows, namespace="test")
        cache.clear()
        memory = state.memory
        assert memory.shared_rows and memory.storage_bytes * len(raw) == memory.kv_bytes
        assert memory.slot_ids.tolist() == [
            [0, 1, 4, 8, 9], [4, 5, 0, -1, -1], [-1, -1, 0, -1, -1], [-1] * 5,
        ]
        assert state.last_route.sum(1).tolist() == [5, 2, 1, 0]
        candidates = torch.randint(3, 119, (len(raw), 3, 4)).to(device)
        for actual, expected in [
            (prediction, gold), (masked, gold),
            (model.branch_logits(candidates, state), model.branch_logits(candidates, reference)),
            (model.decode(candidates[:, 0], state)[0], model.decode(candidates[:, 0], reference)[0]),
        ]:
            torch.testing.assert_close(actual, expected, rtol=3e-5, atol=1e-5)
        # An independent writable fork must drop data that belonged only
        # to other rows. Mutating one fork cannot affect a sibling or the source.
        selected = memory.select(torch.tensor([2, 3, 2], device=device))
        assert not selected.shared_rows
        for layer, original in zip(selected.layers, memory.layers, strict=True):
            for key, value in layer.items():
                assert not value[1].any()
                assert not value[0, :, :2 * memory.patches_per_tile].any()
                assert not value[0, :, 3 * memory.patches_per_tile:].any()
                sibling = value[2].clone()
                before = original[key][0].clone()
                value[0].fill_(55)
                torch.testing.assert_close(value[2], sibling)
                torch.testing.assert_close(original[key][0], before)


@torch.no_grad()
def test_explicit_restriction_and_single_row_visibility():
    model = _model()
    cache = MllamaImageCache(model, max_bytes=0, share_rows=True)
    a, b = torch.randn(2, 3, 16, 16)
    rows = [[a, [7], b, [9]], [b, [1, 4, 8]], [[2, 6, 7, 8]]]
    inputs = cache.prepare(rows, namespace="test")
    inputs["cross_attention_mask"][:, -1] = False
    _, state = model.prefill(**inputs)
    assert state.memory.shared_rows and not state.last_route.any()
    masked = inputs["cross_attention_mask"].clone()
    masked[1, -1, 1, 0] = True
    with pytest.raises(ValueError, match="absent"):
        state.memory.route(masked)
    first, _ = cache.prefill(rows, namespace="test")
    updated, _ = cache.prefill([[a + 1, [7], b, [9]], *rows[1:]], namespace="test")
    torch.testing.assert_close(updated[1:], first[1:])
    assert not torch.equal(first[0], updated[0])


@pytest.mark.parametrize("shared,compact,same", [(False, True, True), (True, False, True), (True, True, False)])
def test_fallback_layout_and_text_only(shared, compact, same):
    model = _model(compact=compact)
    cache = MllamaImageCache(model, max_bytes=0, share_rows=shared)
    a, b = torch.randn(2, 3, 16, 16)
    memory = cache.prepare([[a, [4]], [a.clone() if same else b, [8]]], namespace="test")["memory"]
    assert not memory.shared_rows and memory.kv_bytes == memory.storage_bytes
    assert "memory" not in cache.prepare([[[3]], [[8]]], namespace="test")
    with pytest.raises(ValueError, match="boolean"):
        MllamaImageCache(model, max_bytes=0, share_rows=1)


def test_image_sharing_report(tmp_path, capsys):
    report = tmp_path / "result.json"
    args = ["--tile-size", "16", "--repeats", "1", "--warmup", "0", "--output", str(report)]
    rng = torch.get_rng_state()
    assert main(args) == 0
    assert torch.equal(rng, torch.get_rng_state())
    payload = json.loads(capsys.readouterr().out)
    assert payload == json.loads(report.read_text(encoding="utf-8"))
    assert payload["visible_tiles"] == [3, 2, 2, 1, 0]
    assert payload["private"]["storage_bytes"] == 5 * payload["shared"]["storage_bytes"]
    with pytest.raises(SystemExit):
        main(args)
