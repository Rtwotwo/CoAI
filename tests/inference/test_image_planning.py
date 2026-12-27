"""CPU regressions for planning from validated singleton image spans.

Native processing and page identity references
https://github.com/Rtwotwo/CoAI/tree/main/src/coai/models/vision_language
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from dataclasses import replace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from coai.generation.prefill_inputs import encode_prompts
from coai.generation.prefix.profiling import profile_prefix
from coai.generation.shared_pages import _layout
from coai.generation.vision_suffix import image_spans
from coai.harness.paged_continuous import _prepare
from coai.inference import ContinuousBatcher, ContinuousLimits


PAGE = 7
NS = "photos"


def _model(family):
    model, _, _, _ = _prepare(family, 314, (512, 21), 3, PAGE, torch.device("cpu"))
    return model


def _server(model, *, tenant=1 << 20, waiting=1 << 20, share=True):
    return ContinuousBatcher(
        model, ContinuousLimits(8 << 20, max_waiting_bytes=waiting, resident_bytes=2 << 20),
        decode_backend="paged", page_size=PAGE, share_prefix_pages=True, plan_on_cpu=True,
        direct_suffix=True, batch_vision=True, reuse_image_spans=True, share_queued_images=share,
        max_prepared_image_bytes=4 << 20, max_namespace_prepared_image_bytes=tenant,
    )


def _submit(server, row, name="first"):
    server.submit(name, row, namespace=NS, max_new_tokens=2, stop_token_ids=())
    return server._waiting[name].layout


def _native(model, prompt):
    # Bypass the scheduler's plan lookup entirely, even for identical token rows.
    (row,), _ = model.plan_prefix(prompt, PAGE)
    return _layout(row, NS, PAGE, image_spans(model.config, row))


def _bytes(prompt):
    return sum(t.numel() * t.element_size() for t in prompt.values())


@pytest.mark.parametrize("family", ["mistral3", "ministral3_vl", "qwen2_5_vl", "qwen3_vl"])
def test_shared_submit_exceeds_native_scratch_at_exact_limits(family):
    model = _model(family)
    if family.startswith("qwen"):
        images = [torch.ones(3, 16, 32)]
        order = [0, 0, 0, 0]
    else:
        images = [torch.ones(3, 8, 32), torch.ones(3, 32, 8)]
        order = [0, 1]

    def row(items):
        return [[41, 42], *(items[i] for i in order), [43]]

    singletons = encode_prompts(model.config, [[x] for x in images])
    native, = encode_prompts(model.config, [row(images)])
    tenant = sum(map(_bytes, singletons))
    waiting = _bytes({k: native[k] for k in ("input_ids", "attention_mask")})
    pixels = native["pixel_values"]
    assert pixels.numel() * pixels.element_size() > max(tenant, waiting)
    if family.startswith("qwen"):
        patches = singletons[0]["pixel_values"].size(0)
        assert patches > 1 and pixels.size(0) == len(order) * patches
    else:
        assert pixels.shape == (2, 3, 32, 32)

    server = _server(model, tenant=tenant, waiting=waiting)
    handles = [server.prepare_image(x, namespace=NS) for x in images]
    assert server.prepared_image_info().tensor_bytes == tenant
    with pytest.raises(BufferError):
        _submit(server, row(handles) + [[44]])
    assert server.idle and not server.prepared_image_info().uses
    assert not server.queued_image_info().references and not server._arena._plans

    with profile_prefix("cpu") as trace:
        layout = _submit(server, row(handles))
    assert (trace.media_assembly_bytes, trace.media_assembly_peak) == (0, 0)
    assert layout == _native(model, native)
    assert server.info().waiting_bytes == waiting
    assert server.prepared_image_info().tensor_bytes == tenant
    info = server.queued_image_info()
    assert (info.images, info.references) == (len(images), len(order))
    assert info.avoided_bytes == _bytes(native) - waiting


@pytest.mark.parametrize("family", ["llama4", "internvl", "llava_next"])
def test_relocated_tile_groups_match_native_blocks_across_page_boundaries(family, monkeypatch):
    model = _model(family)
    server = _server(model)
    wide = torch.arange(3 * 16 * 64, dtype=torch.float32).reshape(3, 16, 64) / 3072
    small = torch.ones(3, 16, 16)
    a, b = [server.prepare_image(x, namespace=NS) for x in (wide, small)]

    def row(first, second, shift):
        return [[49] * shift, first, second, [53] * (PAGE + 2), first, [55]]

    shifts = (1, PAGE + 1)
    native = encode_prompts(model.config, [row(wide, small, n) for n in shifts])
    expected = [_native(model, p) for p in native]

    def unexpected(*args, **kwargs):
        pytest.fail("The native media planner ran again after registration")

    monkeypatch.setattr(model, "_plan_cpu_prefix", unexpected)
    first, moved = [_submit(server, row(a, b, n), str(n)) for n in shifts]
    assert [first, moved] == expected
    assert moved.images == tuple(replace(s, start=s.start + PAGE, stop=s.stop + PAGE) for s in first.images)
    if family == "llava_next":
        # Each group occupies one image slot, even when its tile count differs.
        assert [s.offset for s in first.images] == [0, 1, 2]
        assert first.images[0].count > first.images[1].count > 1
    else:
        assert len(first.images) > 3
        assert [s.offset for s in first.images] == list(range(len(first.images)))


class _PixelAllocations(TorchDispatchMode):
    """Record large new storages during one submit, ignoring views of registered pixels.

    https://docs.pytorch.org/docs/stable/notes/extending.html#extending-all-torch-api-with-modes
    """

    def __init__(self, pixels):
        super().__init__()
        self.borrowed = {p.untyped_storage().data_ptr() for p in pixels}
        self.threshold = min(p.numel() * p.element_size() for p in pixels)
        self.allocations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(result):
            if isinstance(tensor, torch.Tensor):
                storage = tensor.untyped_storage()
                if storage.nbytes() >= self.threshold and storage.data_ptr() not in self.borrowed:
                    self.allocations.append((str(func), storage.nbytes()))
        return result


def test_shared_submit_has_no_pixel_sized_temporaries():
    model = _model("mistral3")
    images = [torch.ones(3, 16, 32), torch.ones(3, 32, 16)]
    for share in (False, True):
        server = _server(model, share=share)
        handles = [server.prepare_image(x, namespace=NS) for x in images]
        pixels = [server._images._entries[h].prompt["pixel_values"] for h in handles]
        with _PixelAllocations(pixels) as audit:
            _submit(server, handles)
        if share:
            assert not audit.allocations
        else:
            # Positive control on the same inputs and a generous queue budget.
            assert audit.allocations


@pytest.mark.parametrize("kind", ["private", "raw", "mixed_dtype"])
def test_private_fallback_charges_full_native_payload(kind):
    model = _model("qwen3_vl")
    a = torch.ones(3, 16, 32)
    b = torch.ones(3, 16, 16, dtype=torch.float64 if kind == "mixed_dtype" else a.dtype)
    native, = encode_prompts(model.config, [[a, b]])
    server = _server(model, share=kind != "private", waiting=_bytes(native) - 1)
    first = server.prepare_image(a, namespace=NS)
    second = b if kind == "raw" else server.prepare_image(b, namespace=NS)
    with pytest.raises(BufferError):
        _submit(server, [first, second])
    assert server.idle and not server.prepared_image_info().uses
    assert not server.queued_image_info().references and not server._arena._plans


def test_private_trace_counts_each_join_and_reports_largest_canvas():
    model = _model("mistral3")
    server = _server(model, share=False)
    a, b = torch.ones(3, 8, 32), torch.ones(3, 32, 8)
    x, y = [server.prepare_image(image, namespace=NS) for image in (a, b)]
    native = encode_prompts(model.config, [[a, b], [a, a]])
    sizes = [_bytes({k: p[k] for k in ("pixel_values", "image_sizes")}) for p in native]
    assert sizes[0] > sizes[1]
    with profile_prefix("cpu") as trace:
        _submit(server, [x, y])
        _submit(server, [x, x], "smaller")
    assert trace.media_assembly_bytes == sum(sizes)
    assert trace.media_assembly_peak == max(sizes)


def test_plan_lookup_binds_missing_media_fields_and_rejects_stale_spans(monkeypatch):
    model = _model("qwen3_vl")
    server = _server(model)
    wide = torch.ones(3, 16, 32)
    variants = [wide, wide.transpose(1, 2), wide * 2]
    handles = [server.prepare_image(x, namespace=NS) for x in variants]
    native = encode_prompts(model.config, [[wide, x] for x in variants])
    assert all(torch.equal(p["input_ids"], native[0]["input_ids"]) for p in native)
    assert torch.equal(native[0]["pixel_values"], native[1]["pixel_values"])
    assert torch.equal(native[0]["image_grid_thw"], native[2]["image_grid_thw"])
    h = handles[0]
    layouts = [_submit(server, [h, other], str(i)) for i, other in enumerate(handles)]
    assert layouts == [_native(model, p) for p in native]
    assert len({layout.keys[-1] for layout in layouts}) == 3

    def state():
        return server.info(), server.prepared_image_info(), server.queued_image_info(), dict(server._arena._plans)

    before = state()
    with pytest.raises(ValueError):
        _submit(server, [h, [model.config.image_token_id], h])
    assert state() == before

    # Simulate stale registration metadata while preserving the field fingerprints.
    record = server._images._entries[h]
    span, = record.spans
    with monkeypatch.context() as patch:
        stale = replace(record, spans=(replace(span, count=span.count + 1),))
        patch.setitem(server._images._entries, h, stale)
        for row in ([h, h], [[48], h, h]):  # Existing lookup and cold plan.
            with pytest.raises(ValueError):
                _submit(server, row)
            assert state() == before
    assert _submit(server, [h, h]) is layouts[0]
