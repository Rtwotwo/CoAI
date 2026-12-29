"""Exercise the full indexed vision path under changing prompts and forks."""

import json
import sys

import pytest
import torch

from coai.harness import MllamaBatcher, MultimodalHarness
from coai.harness.bench import main
from coai.harness.kv.precision_replay import _fp32_math
from coai.harness.vlm import benchmark_image_index
from coai.inference import MllamaImageCache
from coai.models import AutoConfig, AutoModelForImageTextToText, MllamaProcessor
from coai.nn.attn.cross import TileIndex


def _model(device="cpu", compact=True):
    config = AutoConfig.for_model(
        "mllama", compact_memory=compact, vision_config=dict(image_size=16, patch_size=4),
        cross_query_chunk_size=2, text_query_chunk_size=3,
    )
    model = AutoModelForImageTextToText.from_config(config).to(device).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "gate" in name and param.ndim == 1:
                param.fill_(0.49)
    return model


def _images():
    return torch.randn(3, 16, 32), torch.randn(3, 16, 16), torch.randn(3, 16, 16)


def _rows(a, b, c):
    return [[a, b, [4, 6]], [c, [2], a, [4, 8]], [b, c, b, [8]], [[3]]]


def _check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=3e-5)


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")),
])
@pytest.mark.parametrize("block", [1, 2, 3])
@torch.no_grad()
def test_partial_overlap_decode_branches_and_forks(block, device):
    with _fp32_math(torch.device(device)), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        model = _model(device)
        raw = _images()
        rows = _rows(*raw)
        inputs = {key: value.to(device) for key, value in MllamaProcessor(model.config)(rows).items()}
        expected, reference = model.prefill(**inputs)
        bank = MllamaImageCache(
            model, max_bytes=8 << 20, max_prepared_image_bytes=8 << 20,
            share_rows=True, indexed_tile_block=block,
        )
        a, b, c = bank.prepare_images(raw, namespace="gallery")
        mixed = _rows(a, b, c)
        # Raw and prepared copies of the same pixels have one identity.
        mixed[2][2] = raw[1].clone()
        actual, state = bank.prefill(mixed, namespace="gallery")
        _check(actual, expected)
        memory = state.memory
        assert memory.tile_index.ids.tolist() == [[0, 1, 2], [3, 0, 1], [2, 3, 2], [-1, -1, -1]]
        assert memory.slot_ids.tolist() == [[0, 1, 4], [0, 4, 5], [0, 4, 8], [-1, -1, -1]]
        assert state.last_route.sum(1).tolist() == [3, 2, 3, 0]
        assert memory.tile_index.nbytes == 12 * 8
        assert memory.layer_kv_bytes == reference.memory.layer_kv_bytes
        assert memory.storage_bytes * 3 == memory.kv_bytes
        assert bank.info().misses == 3
        if device == "cuda":
            state.record_stream(torch.cuda.current_stream())
        bank.clear()
        candidates = torch.randint(3, 119, (4, 3, 5)).to(device)
        mask = torch.ones_like(candidates, dtype=torch.bool)
        mask[2, 1, 2:4] = False
        _check(model.branch_logits(candidates, state, attention_mask=mask),
               model.branch_logits(candidates, reference, attention_mask=mask))
        current = state
        other = reference
        for step in (candidates[:, 0, :1], candidates[:, 0, 1:]):
            actual, current = model.decode(step, current)
            expected, other = model.decode(step, other)
            _check(actual, expected)
            assert current.memory is memory
        owners = torch.tensor([2, 3, 1, 2], device=device)
        private = current.select(owners)
        assert private.memory.tile_index is None and not private.memory.shared_rows
        _check(model.decode(candidates[:, 1], private)[0],
               model.decode(candidates[:, 1], other.select(owners))[0])
        for layer, original in zip(private.memory.layers, memory.layers, strict=True):
            for key, value in layer.items():
                assert not value[1].any()
                saved = original[key].clone()
                twin = value[3].clone()
                value[0].zero_()
                torch.testing.assert_close(original[key], saved)
                torch.testing.assert_close(value[3], twin)


@torch.no_grad()
def test_duplicate_marker_mask_and_diagnostic_attention():
    model = _model()
    a, b, c = _images()
    rows = _rows(a, b, c)
    cache = MllamaImageCache(model, max_bytes=0, indexed_tile_block=1)
    prompt = cache.prepare(rows, namespace="mask")
    # Remove the first copy of B only. Its later occurrence must retain
    # attention mass even though the two markers address the same keys.
    prompt["cross_attention_mask"][2, -1, 0] = False
    prompt["cross_attention_mask"][0, -1] = False
    raw = MllamaProcessor(model.config)(rows)
    raw["cross_attention_mask"] = prompt["cross_attention_mask"]
    actual = model.model.inspect(**prompt, output_attentions=True)
    expected = model.model.inspect(**raw, output_attentions=True)
    _check(actual.last_hidden_state, expected.last_hidden_state)
    _check(model(**prompt), model(**raw))
    for i in model.config.text_config.cross_attention_layers:
        weights = actual.attentions[i]
        _check(weights, expected.attentions[i])
        patches = prompt["memory"].patches_per_tile
        assert not weights[0, :, -1].any()
        assert not weights[2, :, -1, :patches].any()
        assert weights[2, :, -1, 2 * patches:].sum() > 0
    prompt["cross_attention_mask"][1, 0, 1, 0] = True
    with pytest.raises(ValueError):
        model.prefill(**prompt)


def test_streaming_path_has_no_full_gather(monkeypatch):
    model = _model()
    cache = MllamaImageCache(model, max_bytes=0, indexed_tile_block=2)

    def reject(*args, **kwargs):
        pytest.fail("A streamed cross layer materialized private rows")

    monkeypatch.setattr(TileIndex, "materialize", reject)
    rows = _rows(*_images())
    _, state = cache.prefill(rows, namespace="test")
    model.decode(torch.ones(4, 2, dtype=torch.long), state)
    model.branch_logits(torch.ones(4, 2, 2, dtype=torch.long), state)


def test_prefer_zero_stride_when_union_fits_and_keep_ordinary_text_path():
    model = _model()
    cache = MllamaImageCache(model, max_bytes=0, share_rows=True, indexed_tile_block=2)
    a, b, _ = _images()
    _, state = cache.prefill([[a, b, [1]], [b, [2]]], namespace="group")
    assert state.memory.shared_rows and state.memory.tile_index is None
    _, text = cache.prefill([[[1, 2]], [[7]]], namespace="group")
    assert text.memory is None
    _, duplicate = cache.prefill([[a, a, [4]]], namespace="group")
    assert duplicate.memory.tile_index.tiles == 2
    assert duplicate.memory.storage_bytes * 2 == duplicate.memory.kv_bytes


@pytest.mark.parametrize("shared", [True, False])
def test_bucket_budgets_and_reordered_ragged_candidates(shared):
    model = _model()
    rows = _rows(*_images())
    bank = MllamaImageCache(model, max_bytes=0, indexed_tile_block=1)
    batcher = MllamaBatcher(model, max_batch_size=3, candidate_chunk_size=2, max_kv_bytes=125_000)
    args = dict(image_cache=bank, namespace="test")
    assert batcher.plan(rows, **args) == batcher.plan(rows)
    candidates = torch.randint(3, 119, (4, 3, 5))
    lengths = torch.tensor([[2, 3, 4], [5, 1, 3], [3, 3, 2], [5, 1, 1]])
    candidates[torch.arange(5) >= lengths[..., None]] = -100
    baseline = MultimodalHarness(model).teacher_force(MllamaProcessor(model.config)(rows), candidates, lengths)
    result = batcher.score(rows, candidates, lengths, shared=shared, **args)
    _check(result.log_probs, baseline.log_probs)


def test_invalid_policy():
    model = _model()
    for value in (True, -1, 0, 1.5):
        with pytest.raises(ValueError, match="positive"):
            MllamaImageCache(model, max_bytes=0, indexed_tile_block=value)
    with pytest.raises(ValueError, match="compact"):
        MllamaImageCache(_model(compact=False), max_bytes=0, indexed_tile_block=1)


def test_cli_index_report(monkeypatch, tmp_path, capsys):
    path = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", [
        "coai-bench", "image-index", "--tile-size", "16", "--blocks", "1", "5",
        "--warmup", "0", "--repeats", "1", "--output", str(path),
    ])
    rng = torch.get_rng_state()
    threads = torch.get_num_threads()
    assert main() == 0
    assert torch.equal(rng, torch.get_rng_state()) and threads == torch.get_num_threads()
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(path.read_text(encoding="utf8"))
    assert report["visible_tiles"] == [3, 2, 5, 2, 4, 2, 0]
    private = report["layouts"]["private"]
    for key in ("block_1", "block_5"):
        record = report["layouts"][key]
        assert record["logical_kv_bytes"] == private["storage_bytes"]
        assert 35 * record["storage_bytes"] == 6 * private["storage_bytes"]
        assert record["index_bytes"] == 35 * 8
        assert record["prefill"]["incremental_peak_bytes"] is None
    with pytest.raises(SystemExit):
        main()
    for blocks in ([], [1, 1], [True], [-1]):
        with pytest.raises(ValueError):
            benchmark_image_index(blocks=blocks)
