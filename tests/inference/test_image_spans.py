"""Prove equivalence of native and registered image identities after edits.

Compare complete native layouts before admission and logical pages after
each incremental step. Matching token IDs alone can hide position errors.
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import replace

import pytest
import torch

from coai.generation.prefill_inputs import PREFILL_FAMILIES, encode_prompts
from coai.generation.prefix.plan import block_identity
from coai.generation.prefix.profiling import profile_prefix
from coai.harness.kv.paged_continuous import _prepare
from coai.inference import ContinuousBatcher, ContinuousLimits


DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() and not torch.version.hip else ["cpu"]
LIMITS = ContinuousLimits(8 << 20, max_active=5, resident_bytes=3 << 20)
MEDIA = {"image", "projection", "pixel_mask", "pixel_values", "pixel_attention_mask"}


def _fixture(family, device="cpu"):
    model, rows, _, _ = _prepare(family, 314, (320, 21, 17), 6, 7, torch.device(device))
    a, b = rows[0][0], rows[1][0]
    if family in ("qwen2_5_vl", "qwen3_vl"):
        # The packed axis counts patches. Move a non-square grid so the
        # logical rotary cursor diverges from the physical KV length.
        a = torch.cat([a, a.flip(-1)], dim=-1)
    return model, a, b


def _engine(model, reuse=True, limits=LIMITS, maximum=2 << 20, size=7):
    return ContinuousBatcher(
        model, limits, page_size=size, share_prefix_pages=True, plan_on_cpu=True,
        decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        direct_suffix=True, batch_suffix=True, batch_vision=True, vision_cache_bytes=1 << 20,
        max_prepared_image_bytes=maximum, reuse_image_spans=reuse,
    )


def _submit(server, row, name="question", namespace="album"):
    server.submit(name, row, namespace=namespace, max_new_tokens=3, stop_token_ids=())
    return server._waiting[name].layout


def _history(server, name):
    """Gather only initialized columns from every K and V plane."""
    arena = server._arena
    slot = server._active[name].slot
    pages = arena._leases[slot.lease]
    columns = [p * arena.page_size + i for p in pages for i in range(arena.page_size)]
    indices = torch.tensor(columns[:slot.length], device=slot.cursor.device, dtype=torch.long)
    return slot.cursor, arena._storage.index_select(1, indices)


def _step(server):
    return [(e.request_id, e.index, e.token_id, e.logprob, e.prompt_tokens, e.matched_tokens, e.finish_reason)
            for e in server.step()]


def _replay(a, b):
    outputs = []
    while not a.idle or not b.idle:
        expected, actual = _step(a), _step(b)
        assert actual == expected
        outputs.extend(actual)
        assert a._active.keys() == b._active.keys()
        for name in a._active:
            torch.testing.assert_close(_history(a, name), _history(b, name), rtol=0, atol=0)
        assert a.page_info() == b.page_info() and a.vision_info() == b.vision_info()
    return outputs


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
@pytest.mark.parametrize("device", DEVICES)
def test_reordered_images_keep_physical_pages_and_logical_positions(family, device):
    model, a, b = _fixture(family, device)
    reference, server = _engine(model, False), _engine(model)
    with profile_prefix("cpu") as registration:
        with torch.inference_mode():
            one, two = [server.prepare_image(x, namespace="album") for x in (a, b)]
    assert registration.fingerprint_bytes["pixel_values"] > 0
    layouts = []
    for i, (raw, prepared) in enumerate((
        ([[43] * 19, a, [42], b, [57]], [[43] * 19, one, [42], two, [57]]),
        ([[43] * 19, a, [49] * 5, b, [57]], [[43] * 19, one, [49] * 5, two, [57]]),
        ([[43] * 29, b, [47], a, [52], b], [[43] * 29, two, [47], one, [52], two]),
    )):
        expected = _submit(reference, raw)
        with profile_prefix("cpu") as submission:
            layout = _submit(server, prepared)
        assert layout == expected and layout.images
        assert submission.fingerprint_bytes == {"input_ids": 8 * layout.length, "attention_mask": layout.length}
        layouts.append(layout)
        events = _replay(reference, server)
        assert len(events) == 3
        if i == 1:
            assert events[0][5] >= 14
    assert layouts[0].images[-1].identity == layouts[2].images[0].identity
    assert layouts[0].images[-1].start != layouts[2].images[0].start
    assert layouts[0].keys[-1] != layouts[1].keys[-1] != layouts[2].keys[-1]
    assert server.prepared_image_info().uses == 7
    assert server.vision_info().hits > 0
    server.clear_namespace("album")
    assert not server.info().resident_bytes and not server.prepared_image_info().tensor_bytes


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
def test_mixed_raw_and_registered_inputs_hash_only_raw_media(family):
    model, a, b = _fixture(family)
    server, direct = _engine(model), _engine(model, False)
    h = server.prepare_image(a, namespace="album")
    with profile_prefix("cpu") as isolated:
        _submit(direct, [b], "single")
    direct.cancel("single")
    with profile_prefix("cpu") as mixed:
        actual = _submit(server, [[47], h, b, [50], h])
    expected = _submit(direct, [[47], a, b, [50], a])
    assert actual == expected
    assert {k: v for k, v in mixed.fingerprint_bytes.items() if k in MEDIA} == {
        k: v for k, v in isolated.fingerprint_bytes.items() if k in MEDIA
    }
    assert server.release_image(h, namespace="album")
    assert not server.prepared_image_info().tensor_bytes
    _replay(direct, server)


@pytest.mark.parametrize("family", PREFILL_FAMILIES)
def test_same_prompt_order_handles_and_namespace_determine_plan_hits(family):
    model, a, b = _fixture(family)
    server = _engine(model, size=3)
    a, b = b.clone(), b.flip(-1)
    one, two = (server.prepare_image(x, namespace="album") for x in (a, b))
    first = _submit(server, [one, [45], two])
    same = _submit(server, [one, [45], two], "same")
    swapped = _submit(server, [two, [45], one], "swapped")
    assert first is same
    assert swapped.images[0].identity != first.images[0].identity
    assert swapped.keys[-1] != first.keys[-1]
    other = [server.prepare_image(x, namespace="other") for x in (a, b)]
    isolated = _submit(server, [other[0], [45], other[1]], "other", "other")
    assert first.images == isolated.images and set(first.keys).isdisjoint(isolated.keys)
    with pytest.raises(ValueError, match="Invalid prepared"):
        _submit(server, [one], "wrong", "other")
    assert server.clear_namespace("album") == 3
    assert server.prepared_image_info().images == 2
    assert server.clear_namespace("other") == 1
    assert not server.info().waiting_bytes and server.prepared_image_info().uses == 8


def test_casting_changes_a_projection_key_even_when_values_are_equal():
    model, a, b = _fixture("qwen3_vl")
    server = _engine(model)
    first, second = (server.prepare_image(x, namespace="album") for x in (a.half(), b.double()))
    before = _submit(server, [first])
    with profile_prefix("cpu") as trace:
        converted = _submit(server, [first, [41], second], "converted")
    expected = _submit(server, [a.half(), [41], b.double()], "raw")
    assert converted == expected
    assert before.images[0].identity != converted.images[0].identity
    assert trace.fingerprint_bytes["image"] > 0


@pytest.mark.parametrize("family", ["idefics3", "smolvlm"])
def test_zero_slot_after_tower_cast_is_rejected_before_publication(family):
    model, a, _ = _fixture(family)
    model.half()
    server = _engine(model)
    invisible = torch.full_like(a, 1e-12)
    with pytest.raises(ValueError, match="nonzero"):
        server.prepare_image(invisible, namespace="album")
    assert not server.prepared_image_info().prepared
    valid = server.prepare_image(a, namespace="album")
    with pytest.raises(ValueError, match="nonzero"):
        _submit(server, [valid, [42], invisible])
    assert server.idle and server.prepared_image_info().uses == 0


def test_no_layout_publication_if_native_metadata_drifts(monkeypatch):
    model, a, _ = _fixture("qwen2_5_vl")
    server = _engine(model)
    h = server.prepare_image(a, namespace="album")
    original = model._plan_cpu_prefix

    def shifted(prompt, size, *, image_hints):
        start, = image_hints
        image_hints[start] = replace(image_hints[start], offset=17)
        return original(prompt, size, image_hints=image_hints)

    monkeypatch.setattr(model, "_plan_cpu_prefix", shifted)
    with pytest.raises(ValueError, match="geometry"):
        _submit(server, [[53], h])
    assert not server._arena._plans and server.idle
    assert server.prepared_image_info().uses == 0


@pytest.mark.parametrize("family", ["idefics3", "smolvlm", "qwen2_5_vl", "qwen3_vl"])
def test_identical_processed_pixels_need_the_mask_or_grid(family):
    model, a, _ = _fixture(family)
    if family.startswith("qwen"):
        # Identical packed patches, different spatial merge-cell positions.
        a = torch.ones(3, 16, 32)
        b = a.transpose(-1, -2)
        field = "image_grid_thw"
    else:
        # Only the bottom half of the first canvas is real zero-valued data.
        a[:, 8:] = 0
        b = a[:, :8]
        field = "pixel_attention_mask"
    x, y = encode_prompts(model.config, [[a], [b]])
    assert torch.equal(x["input_ids"], y["input_ids"])
    assert torch.equal(x["pixel_values"], y["pixel_values"])
    assert not torch.equal(x[field], y[field])
    server, reference = _engine(model), _engine(model, False)
    one, two = [server.prepare_image(image, namespace="album") for image in (a, b)]
    first = _submit(server, [one, [51], two])
    second = _submit(server, [two, [51], one], "swapped")
    assert first.images[0].identity != second.images[0].identity
    assert first.keys[-1] != second.keys[-1]
    assert first == _submit(reference, [a, [51], b])
    assert second == _submit(reference, [b, [51], a], "swapped")
    _replay(reference, server)


def test_budget_and_model_revision_precede_span_reuse():
    model, a, _ = _fixture("mistral3")
    encoded, = encode_prompts(model.config, [[a]])
    n = sum(x.numel() * x.element_size() for x in encoded.values())
    server = _engine(model, limits=replace(LIMITS, max_waiting_bytes=n), maximum=n)
    h = server.prepare_image(a, namespace="album")
    with pytest.raises(BufferError):
        server.prepare_image(a, namespace="album")
    with pytest.raises(BufferError):
        _submit(server, [h, h])
    assert server.idle and not server.prepared_image_info().uses
    _submit(server, [h])
    assert server.info().waiting_bytes == n
    server.cancel("question")
    with torch.no_grad():
        model.embedding.weight.add_(0.001)
    with pytest.raises(RuntimeError, match="reset"):
        _submit(server, [h])
    server.reset()
    with pytest.raises(ValueError, match="Invalid prepared"):
        _submit(server, [h])


def test_image_span_policy_requires_host_planning_and_explicit_budget():
    model, _, _ = _fixture("llava")
    for reuse, host, maximum in [(1, True, 100), (True, False, 100), (True, True, 0)]:
        with pytest.raises(ValueError, match="reuse_image_spans"):
            ContinuousBatcher(model, LIMITS, decode_backend="paged", share_prefix_pages=True,
                              plan_on_cpu=host, max_prepared_image_bytes=maximum, reuse_image_spans=reuse)


def test_fingerprint_byte_accounting_is_logical_and_local():
    view = torch.rand(16, 8, dtype=torch.float64)[:, ::2]
    with profile_prefix("cpu") as trace:
        block_identity([], kind="projection", pixels=view)
        block_identity([], kind="projection", pixels=view)
        block_identity([1, 2, 3])
    assert trace.fingerprint_bytes == {"projection": 2 * 16 * 4 * 8}
    with profile_prefix("cpu") as another:
        block_identity([4])
    assert not another.fingerprint_bytes
