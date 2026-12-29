"""Cross-check owned host layouts, native suffix packing and device transfers."""

from dataclasses import fields, is_dataclass

import pytest
import torch

from coai.generation.prefill_inputs import PREFILL_FAMILIES, collate_prompts, encode_prompts
from coai.generation.shared_pages import _layout
from coai.generation.vision_suffix import host_suffix, image_spans
from coai.harness.kv.paged_continuous import _prepare
from coai.harness.kv.prefix_planning import TransferProbe
from coai.inference import ContinuousBatcher, ContinuousLimits


CUDA = torch.cuda.is_available() and not torch.version.hip
DEVICES = ["cpu", "cuda"] if CUDA else ["cpu"]


def _model(family, device):
    model, sources, _, _ = _prepare(family, 314, (128, 21, 17), 6, 7, torch.device(device))
    return model, sources[0][0], sources[1][0]


def _engine(model, host, policy="vision"):
    return ContinuousBatcher(
        model, ContinuousLimits(12 << 20, max_active=6, resident_bytes=5 << 20),
        decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        page_size=7, share_prefix_pages=True, plan_on_cpu=host,
        batch_shared_prefill=policy == "vision", direct_suffix=policy != "restore",
        batch_suffix=policy in ("packed", "vision"), batch_vision=policy == "vision",
        vision_cache_bytes=1 << 20 if policy == "vision" else 0,
    )


def _check_immutable(value):
    """The page index must not keep pixel buffers or tensor views alive."""
    if is_dataclass(value):
        assert value.__dataclass_params__.frozen
        for field in fields(value):
            _check_immutable(getattr(value, field.name))
    elif isinstance(value, tuple):
        for item in value:
            _check_immutable(item)
    else:
        assert isinstance(value, (str, bytes, int))


def _submit(engine, name, row, namespace="demo"):
    engine.submit(name, row, namespace=namespace, max_new_tokens=4, stop_token_ids=())
    return engine._waiting[name].layout


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_host_plan_preserves_content_keys_and_every_legal_suffix(family, device):
    model, a, b = _model(family, device)
    row = [[37] * 17, a, [42] * 27, b, [57] * 17, a.clone(), [59] * 9]
    prompt, = encode_prompts(model.config, [row])
    native = collate_prompts(model.config, [prompt], device=device)
    (expected,), _ = model.plan_prefix(native, 7)
    layout = _layout(expected, "demo", 7, image_spans(model.config, expected))
    engine = _engine(model, True)
    with TransferProbe() as probe:
        original = _submit(engine, "first", row)
        alias = _submit(engine, "alias", row)
        other = _submit(engine, "other", row, "other")
        edited = _submit(engine, "changed", [*row[:3], b.flip(-1), *row[4:]])
    assert not any(probe.report().values())
    _check_immutable(original)
    assert original == layout and alias is original
    assert original.images == other.images and not set(original.keys).intersection(other.keys)
    assert original.keys[0] == edited.keys[0] and original.keys[-1] != edited.keys[-1]
    assert original.images[0].identity == edited.images[0].identity
    assert original.images != edited.images

    # Compare the actual input dictionaries, including shapes, masks,
    # unpadding, patch offsets and repeated images at different positions.
    for stop in layout.stops:
        if not 0 < stop < layout.length:
            continue
        matched = next(i + 1 for i, block in enumerate(expected.blocks) if block.stop == stop)
        suffix = expected.suffix(matched)
        with TransferProbe() as probe:
            staged = host_suffix(model.config, prompt, original, stop, torch.device(device))
        torch.testing.assert_close(staged, suffix, atol=0, rtol=0, check_device=False)
        counts = probe.report()
        assert not counts["d2h_calls"]
        if device == "cuda":
            assert counts["h2d_bytes"] == sum(x.numel() * x.element_size() for x in staged.values())
    for invalid in (0, 1, layout.length):
        with pytest.raises(ValueError, match="boundary"):
            host_suffix(model.config, prompt, original, invalid, torch.device(device))
    assert engine.clear_namespace("demo") == 3
    assert engine.clear_namespace("other") == 1
    assert engine.info().waiting_bytes == 0


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("policy", ["restore", "direct", "packed", "vision"])
@torch.no_grad()
def test_same_requests_same_outputs_without_device_planning(family, device, policy, monkeypatch):
    model, a, b = _model(family, device)
    rows = [[[43] * 76], [a, [44] * 67], [b, [48], a, [49]],
            [a, [44] * 67 + [51], b, [55]], [a, [44] * 67 + [53], a, [56]]]

    def replay(host):
        engine = _engine(model, host, policy)
        result = []
        for i, row in enumerate(rows):
            with TransferProbe() as probe:
                _submit(engine, str(i), row)
            if host or device == "cpu":
                assert not any(probe.report().values())
            else:
                assert probe.report()["h2d_bytes"] > 0
            if i == 2:
                result.extend(engine.step())
        while not engine.idle:
            result.extend(engine.step())
        stats = engine.page_info()
        assert stats.partial_hits >= 2 and len(result) == 20
        assert stats.direct_hits > 0 if policy != "restore" else stats.restored_columns > 0
        vision = engine.vision_info() if policy == "vision" else None
        engine.clear_namespace("demo")
        engine.reset()
        assert engine.info().resident_bytes == 0
        return [(e.request_id, e.index, e.matched_tokens, e.token_id, e.logprob) for e in result], stats, vision

    expected = replay(False)

    def unexpected(*args, **kwargs):
        pytest.fail("Neither admission nor partial execution should replan a device prompt")

    monkeypatch.setattr(model, "plan_prefix", unexpected)
    assert replay(True) == expected


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
def test_invalid_image_run_cannot_borrow_a_valid_plan(family, monkeypatch):
    from coai.inference import continuous

    model, image, _ = _model(family, "cpu")
    engine = _engine(model, True)
    row = [[47] * 16, image, [51] * 7]
    _submit(engine, "ok", row)
    before = engine.info()
    prompt, = encode_prompts(model.config, [row])
    ids = prompt["input_ids"][0]
    index = int((ids == model.config.image_token_id).nonzero()[0, 0])
    ids[index] = 55
    monkeypatch.setattr(continuous, "encode_prompts", lambda *_: (prompt,))
    with pytest.raises(ValueError, match="[Ii]mage"):
        _submit(engine, "bad", row)
    assert engine.info() == before
    assert len(engine._arena._plans) == 1
    assert engine.cancel("ok")


@pytest.mark.parametrize("host, shared", [(1, True), (True, False), ("cpu", True)])
def test_cpu_planning_requires_explicit_shared_pages(host, shared):
    model, _, _ = _model("llama4", "cpu")
    with pytest.raises(ValueError, match="plan_on_cpu"):
        ContinuousBatcher(model, ContinuousLimits(1 << 20), decode_backend="paged",
                          share_prefix_pages=shared, plan_on_cpu=host)


def test_probe_snapshots_exclude_cpu_operations():
    probe = TransferProbe()
    with probe:
        x = torch.ones(4)
        assert x.sum().item() == 4
        x.clone().copy_(x)
    snapshot = probe.report()
    snapshot["h2d_bytes"] = 9
    assert not any(probe.report().values())


@pytest.mark.skipif(not CUDA, reason="Requires CUDA for cross-device copies")
@pytest.mark.parametrize("inference", [False, True])
def test_probe_counts_explicit_copies_and_scalar_reads_once(inference):
    with torch.inference_mode(inference), TransferProbe() as probe:
        x = torch.arange(30).view(5, 6)
        y = x.cuda()
        z = torch.empty_like(y)
        z.copy_(x)
        host = z.cpu()
        value = y[2, 4].item()
    assert value == 16 and torch.equal(host, x)
    assert probe.report() == dict(h2d_bytes=480, h2d_calls=2, d2h_bytes=248, d2h_calls=2)


@pytest.mark.skipif(not CUDA, reason="Requires CUDA for inference tensor dispatch")
@torch.inference_mode()
def test_inference_tensor_to_overloads_charge_the_payload_once():
    x = torch.arange(12, dtype=torch.float32)
    template = torch.empty_like(x, device="cuda")
    with TransferProbe() as probe:
        y = x.to(device="cuda")
        z = x.to(template)
        a = y.to("cpu")
        b = z.to(device="cpu")
        assert bool(y[3])
    assert torch.equal(a, b)
    assert probe.report() == dict(h2d_bytes=96, h2d_calls=2, d2h_bytes=100, d2h_calls=3)
