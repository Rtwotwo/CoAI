"""Exercise Mllama snapshot identity, budget admission and device independence."""

import pickle

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.generation.prefix.profiling import profile_prefix
from coai.harness.kv.precision_replay import _fp32_math
from coai.inference import MllamaImageCache, PreparedImage

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TILE = 3 * 16 * 16 * 4


def engine(device="cpu", **options):
    torch.manual_seed(991)
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("mllama")).to(device).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "gate" in name and parameter.ndim == 1:
                parameter.fill_(0.51)
    limits = {"max_bytes": 100000, "max_prepared_image_bytes": 20 * TILE, **options}
    return MllamaImageCache(model, **limits)


def direct(model, rows):
    device = model.embedding.weight.device
    raw = {name: tensor.to(device) for name, tensor in MllamaProcessor(model.config)(rows).items()}
    return model.prefill(**raw)


@pytest.mark.parametrize("device", DEVICES)
@torch.no_grad()
def test_reorder_interleave_replace_and_rebuild_after_eviction(device):
    bank = engine(device)
    model = bank.model
    a = torch.randn(3, 31, 19).transpose(1, 2)
    b = torch.randn(3, 11, 9)
    c = torch.randn(3, 24, 13)
    original = a.clone()
    with _fp32_math(torch.device(device)):
        with profile_prefix(device) as registration:
            x, y = bank.prepare_images([a, b], namespace="one")
        assert registration.fingerprint_bytes["projection"] == bank.prepared_image_bytes("one")
        assert bank.info().images == 0
        bank.prefill([[x, y, [4]]], namespace="one")
        a.zero_()
        rows = [[y, original, [6], c, [8]], [[1], x, [3]], [[9]]]
        expected = [[b, original, [6], c, [8]], [[1], original, [3]], [[9]]]
        logits, state = bank.prefill(rows, namespace="one")
        assert bank.info().misses == 3 and bank.info().hits == 3
        gold, other = direct(model, expected)
        torch.testing.assert_close(logits, gold, atol=1e-5, rtol=3e-5)
        assert torch.equal(state.last_route, other.last_route)
        assert torch.equal(state.memory.slot_ids, other.memory.slot_ids)
        z = bank.prepare_image(c, namespace="one")
        bank.clear_projections("one")
        with profile_prefix(device) as trace:
            rebuilt, issued = bank.prefill([[y, x, [6], z, [8]], [[1], x, [3]], [[9]]], namespace="one")
        assert not trace.fingerprint_bytes
        assert bank.info().misses == 6 and bank.info().coalesced == 1
        assert bank.prepared_image_info().uses == 8
        torch.testing.assert_close(rebuilt, gold, atol=1e-5, rtol=3e-5)
        bank.clear("one")
        assert bank.prepared_image_info().tensor_bytes == bank.info().tensor_bytes == 0
        suffix = torch.tensor([[1, 2], [5, 8], [7, 6]], device=device)
        result, tail = model.decode(suffix, issued)
        assert tail.memory is issued.memory
        torch.testing.assert_close(result, model.decode(suffix, other)[0], atol=1e-5, rtol=3e-5)
        with pytest.raises(ValueError, match="Unknown"):
            bank.prepare([[x, [2]]], namespace="one")


def test_budget_checks_precede_interpolation_and_failures_are_atomic(monkeypatch):
    import coai.inference.mllama_images as images

    bank = engine(max_prepared_image_bytes=3 * TILE, max_namespace_prepared_image_bytes=2 * TILE)
    a, b = torch.randn(3, 16, 16), torch.randn(3, 16, 32)
    one = bank.prepare_image(a, namespace="one")
    assert bank.prepared_image_bytes("one") == TILE
    before = bank.prepared_image_info()
    with monkeypatch.context() as patch:
        patch.setattr(images, "tile_image", lambda *_: pytest.fail("preflight must run before tiling"))
        with pytest.raises(BufferError):
            bank.prepare_images([a, a], namespace="one")
        with pytest.raises(ValueError):
            bank.prepare_images([a, torch.ones(3, 0, 1)], namespace="two")
    assert before == bank.prepared_image_info()
    two = bank.prepare_image(b, namespace="two")
    with pytest.raises(BufferError):
        bank.prepare_image(a, namespace="third")
    assert bank.prepared_image_info().tensor_bytes == 3 * TILE
    bank.clear("two")
    assert bank.prepared_image_bytes("two") == 0
    assert not bank.release_image(two, namespace="two")
    assert bank.release_image(one, namespace="one")
    assert not bank.release_image(one, namespace="one")
    assert bank.prepared_image_info().released == 2


def test_handles_are_instance_and_namespace_scoped():
    bank = engine()
    other = engine()
    a = torch.randn(3, 16, 16)
    x = bank.prepare_image(a, namespace="one")
    assert isinstance(x, PreparedImage)
    with pytest.raises(TypeError):
        pickle.dumps(x)
    assert not bank.release_image(x, namespace="two")
    for owner, part, scope in ((other, x, "one"), (bank, x, "two"), (bank, PreparedImage(), "one")):
        with pytest.raises(ValueError, match="Unknown"):
            owner.prepare([[a, [3]], [part, [4]]], namespace=scope)
        assert owner.info().misses == 0 and owner.prepared_image_info().uses == 0
    bank.prepare([[x, [5]]], namespace="one")
    assert bank.release_image(x, namespace="one")
    bank.prepare([[a, [5]]], namespace="one")
    assert bank.info().hits == 1
    with pytest.raises(ValueError, match="Unknown"):
        bank.prepare([[x, [5]]], namespace="one")


@torch.no_grad()
def test_dtype_conversion_matches_first_canvas_and_weight_updates_retain_cpu_tiles():
    bank = engine()
    a, b = torch.randn(3, 16, 16), torch.randn(3, 16, 32, dtype=torch.float64)
    x, y = bank.prepare_images([a, b], namespace="team")
    with profile_prefix("cpu") as trace:
        bank.prepare([[x, y, [1]]], namespace="team")
    assert trace.fingerprint_bytes == {"projection": 2 * TILE}
    raw, _ = bank.prefill([[a, b, [1]]], namespace="team")
    assert bank.info().hits == 2
    torch.testing.assert_close(raw, direct(bank.model, [[a, b, [1]]])[0])
    bank.prepare([[y, x, [1]]], namespace="team")
    assert bank.info().images == 4
    bank.model.model.multi_modal_projector.bias.add_(0.2)
    assert bank.info().images == 0 and bank.prepared_image_info().images == 2
    fresh, _ = bank.prefill([[x, y, [1]]], namespace="team")
    torch.testing.assert_close(fresh, direct(bank.model, [[a, b, [1]]])[0])
    assert not torch.allclose(raw, fresh)


def test_disabled_and_invalid_registrations():
    bank = engine(max_prepared_image_bytes=0)
    with pytest.raises(RuntimeError, match="enable"):
        bank.prepare_image(torch.rand(3, 16, 16), namespace="one")
    for value in (0, -1, True, 21 * TILE):
        with pytest.raises(ValueError):
            engine(max_namespace_prepared_image_bytes=value)
    bank = engine()
    with pytest.raises(TypeError, match="CPU"):
        bank.prepare_image(torch.empty(3, 16, 16, device="meta"), namespace="one")
    handle = bank.prepare_image(torch.rand(3, 16, 16), namespace="one")
    with pytest.raises(ValueError, match="CPU"):
        bank.prepare([[handle, torch.empty(3, 16, 16, device="meta")]], namespace="one")
    with pytest.raises(ValueError):
        bank.prepare_images([], namespace="one")
    assert not bank.prepared_image_info().uses
