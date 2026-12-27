"""Physical slot routing must agree with independent per-token visibility."""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.inference import MllamaImageCache
from coai.models.vision_language.mllama import image_routes


@pytest.mark.parametrize("compact", [True, False])
def test_direct_tile_routing_matches_scalar_oracle_with_gaps_and_nonprefix_tiles(compact):
    rng = torch.Generator().manual_seed(45)
    for width in (1, 3, 19, 47):
        seen = torch.rand(8, width, generator=rng) > 0.25
        ids = (torch.rand(8, width, generator=rng) > 0.55).long()
        ids[0].zero_()
        counts = (ids.bool() & seen).sum(1)
        columns = int(counts.max()) + 2
        active = torch.rand(8, columns, 4, generator=rng) > 0.5
        active[:, :, 0] = True
        active &= torch.arange(columns)[None, :, None] < counts[:, None, None]
        slots = torch.arange(columns * 4).expand(8, -1)
        if compact:
            # Deliberately reverse physical order to exercise the slot map.
            slots = slots.masked_fill(~active.flatten(1), -1).sort(descending=True).values
            slots = slots[:, :max(int(active.sum((1, 2)).max()), 1)]
        direct = image_routes(ids, seen, active, 1, slot_ids=slots)
        expected = torch.zeros(8, width, slots.size(1), dtype=torch.bool)
        for row in range(8):
            group, consumed, adjacent = [], 0, False
            for token in range(width):
                if not seen[row, token]:
                    continue
                if ids[row, token] == 1:
                    if not adjacent:
                        group = []
                    group.append(consumed)
                    consumed += 1
                    adjacent = True
                else:
                    adjacent = False
                for col, slot in enumerate(slots[row].tolist()):
                    if slot >= 0 and slot // 4 in group:
                        expected[row, token, col] = active[row, slot // 4, slot % 4]
        assert torch.equal(direct, expected)


@pytest.mark.parametrize("compact", [True, False])
@torch.no_grad()
def test_direct_route_avoids_grid_construction_and_keeps_explicit_restrictions(monkeypatch, compact):
    import coai.models.vision_language.mllama.modeling_mllama as modeling

    torch.manual_seed(144)
    config = AutoConfig.for_model("mllama", compact_memory=compact)
    model = AutoModelForImageTextToText.from_config(config).eval()
    for name, weight in model.named_parameters():
        if "gate" in name and weight.ndim == 1:
            weight.fill_(0.4)
    a, b = torch.randn(3, 12, 11), torch.randn(3, 32, 16)
    rows = [[a, b, [4], a, [5, 6]], [[3, 4]], [[2], b, [6]]]
    gold = MllamaProcessor(config)(rows)
    expected = model(**gold)
    bank = MllamaImageCache(model, max_bytes=100000, max_prepared_image_bytes=50000)
    x, y = bank.prepare_images([a, b], namespace="test")
    request = [[x, y, [4], x, [5, 6]], [[3, 4]], [[2], y, [6]]]
    prompt = bank.prepare(request, namespace="test", include_cross_attention_mask=False)
    assert "cross_attention_mask" not in prompt
    standard = bank.prepare(request, namespace="test")
    standard["cross_attention_mask"][0, -1].zero_()
    _, restricted = model.prefill(**standard)
    assert not restricted.last_route[0].any()
    standard["cross_attention_mask"][0, 0, 1, 0] = True
    with pytest.raises(ValueError, match="future"):
        model.prefill(**standard)

    calls = []

    def compact_only(*args, **kwargs):
        ids = kwargs.get("slot_ids")
        assert ids is not None
        calls.append(ids.shape)
        return image_routes(*args, **kwargs)

    monkeypatch.setattr(modeling, "image_routes", compact_only)
    monkeypatch.setattr("coai.inference.mllama.image_routes", lambda *args: pytest.fail("duplicate routing"))
    torch.testing.assert_close(model(**prompt), expected, atol=1e-5, rtol=3e-5)
    logits, cache = bank.prefill(request, namespace="test")
    torch.testing.assert_close(logits, expected[:, -1], atol=1e-5, rtol=3e-5)
    assert calls == [(3, 4 if compact else 12)] * 2
    assert cache.last_route.sum(1).tolist() == [1, 0, 2]
    bad = prompt["input_ids"].clone()
    bad[0, 0] = 3
    with pytest.raises(ValueError, match="marker"):
        model(**dict(prompt, input_ids=bad))


def test_default_and_explicit_grids_agree_on_training_gradients():
    torch.manual_seed(51)
    config = AutoConfig.for_model("mllama")
    model = AutoModelForImageTextToText.from_config(config).train()
    with torch.no_grad():
        for name, weight in model.named_parameters():
            if "gate" in name and weight.ndim == 1:
                weight.fill_(0.36)
    a = torch.randn(3, 16, 16, requires_grad=True)
    b = torch.randn(3, 16, 32, requires_grad=True)
    rows = [[a, b, [1, 2], a, [4]], [[2, 3]], [b, [5]]]
    direction = torch.randn(3, 6, config.vocab_size)
    weights = (a, b, model.model.multi_modal_projector.weight, model.model.vision_model.patch_embedding.weight)

    def gradients(explicit):
        inputs = MllamaProcessor(config)(rows)
        if not explicit:
            del inputs["cross_attention_mask"]
        return torch.autograd.grad((model(**inputs) * direction).sum(), weights)

    for direct, reference in zip(gradients(False), gradients(True), strict=True):
        assert reference.abs().max() > 0
        torch.testing.assert_close(direct, reference, atol=2e-6, rtol=1e-5)
