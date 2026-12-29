"""Regression coverage for mixed-length multimodal prefill and KV admission."""

import json

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation import MultimodalPrefixCache
from coai.generation.prefix.batch import DENSE_FAMILIES, visible_row
from coai.harness import PREFILL_FAMILIES, PrefillLimits, PrefillRunner, kv_bytes_per_token
from coai.harness.kv.prefill_benchmark import main
from coai.harness.kv.prefill_inputs import collate_prompts, encode_prompts


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _model(name="llama4", device="cpu"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(224)
        return AutoModelForImageTextToText.from_config(AutoConfig.for_model(name)).eval().to(device)


def _image(width=16):
    return torch.linspace(0.01, 0.93, 3 * 16 * width).reshape(3, 16, width)


def _compare(actual, expected, tol=3e-5):
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)


def _observer(model, rows, seen):
    device = model.embedding.weight.device
    suffix = torch.tensor([[33, 37]], device=device)
    prompts = encode_prompts(model.config, rows)

    def check(index, logits, cache):
        data = {key: value.to(device) for key, value in prompts[index].items()}
        scores, expected = model.prefill(**data)
        _compare(logits, scores)
        _compare(cache.kv.layers, expected.kv.layers)
        assert cache.length == expected.length
        assert cache.key_mask.all()
        assert torch.equal(cache.next_position, expected.next_position)
        appended, result = model.decode(suffix, cache)
        # Full teacher forcing on an independent extended image prompt.
        data["input_ids"] = torch.cat((data["input_ids"], suffix), dim=1)
        data["attention_mask"] = torch.ones_like(data["input_ids"], dtype=torch.bool)
        _compare(appended, model(**data)[:, -2:])
        assert torch.equal(result.next_position, cache.next_position + 2)
        seen.append(index)
    return check


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("family", PREFILL_FAMILIES)
def test_compact_delivery_matches_singletons_and_full_teacher_forcing(family, device):
    assert set(PREFILL_FAMILIES) == set(DENSE_FAMILIES)
    model = _model(family, device)
    image = _image()
    rows = [[image, [37, 41, 42, 43]], [image, [37, 41, 42, 44]],
            [[31, 32, 33]], [[30, 31], image.flip(-1), [46]]]
    limits = PrefillLimits(4 << 20, max_bypass=0)
    runner = PrefillRunner(model, limits, resident_bytes=2 << 20, block_size=2)
    reference = PrefillRunner(model, limits).run(rows, namespace="tenant")
    for stage in ("cold_batch", "resident_batch", "mixed_batch"):
        if stage == "mixed_batch":
            rows[0][-1][-1] = 55
            rows[2][0][0] = 59
        seen = []
        report = runner.run(rows, namespace="tenant", consume=_observer(model, rows, seen), measure_peak=True)
        assert seen == list(range(len(rows)))
        group, = report.groups
        assert group.strategy == stage
        assert group.resident_bytes + group.issued_kv_bytes <= limits.max_kv_bytes
        assert group.issued_kv_bytes == group.padded_tokens * kv_bytes_per_token(model)
        assert (group.peak_allocated_bytes is None) == (device == "cpu")
        assert group.ready_ms >= group.wait_ms >= report.encode_ms + report.plan_ms
        if stage != "mixed_batch":
            assert report.first_tokens == reference.first_tokens
        if stage == "resident_batch":
            assert all(r.matched == r.length for r in report.requests)
        elif stage == "mixed_batch":
            assert 0 < report.requests[0].matched < report.requests[0].length
            assert report.requests[2].matched == 0
        else:
            assert not any(r.matched for r in report.requests)


def test_no_forward_for_infeasible_burst_and_exact_fit(monkeypatch):
    model = _model()
    unit = kv_bytes_per_token(model)
    rows = [[[31]], [[35] * 9]]
    calls = []
    original = model.prefill

    def record(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "prefill", record)
    with pytest.raises(ValueError, match="Request 1"):
        PrefillRunner(model, PrefillLimits(9 * unit - 1)).run(rows, namespace="a")
    assert not calls
    resident = 2 * unit
    with pytest.raises(ValueError, match="Request 1"):
        PrefillRunner(model, PrefillLimits(11 * unit - 1), resident_bytes=resident).run(rows, namespace="a")
    result = PrefillRunner(model, PrefillLimits(11 * unit), resident_bytes=resident).run(rows, namespace="a")
    assert result.groups[-1].issued_kv_bytes == 9 * unit


def test_header_only_replay_and_changed_weights(monkeypatch):
    model = _model()
    runner = PrefillRunner(model, PrefillLimits(2 << 20), resident_bytes=1 << 20)
    calls = []
    original = model.forward_features

    def observe(*args, **kwargs):
        calls.append(kwargs["input_ids"].shape[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "forward_features", observe)
    rows = [[_image(32), [45]], [_image(32).flip(-1), [43]]]
    runner.run(rows, namespace="a")
    runner.run(rows, namespace="a")
    assert calls == [2]
    other = [[_image(32) * 0.4, [45]], [_image(32) * 0.6, [43]]]
    changed = runner.run(other, namespace="a")
    assert changed.groups[0].strategy == "marker_replay"
    assert calls == [2, 2]
    with torch.no_grad():
        model.embedding.weight.add_(0.01)
    assert runner.run(other, namespace="a").groups[0].strategy == "cold_batch"
    assert runner.run(other, namespace="b").groups[0].strategy == "cold_batch"
    runner.clear(namespace="a")
    assert runner.run(other, namespace="b").groups[0].strategy == "resident_batch"


def test_mid_batch_eviction_cannot_change_an_issued_row():
    model = _model("llava")
    unit = kv_bytes_per_token(model)
    summary = model.embedding.weight[0].numel() * model.embedding.weight.element_size()
    store = MultimodalPrefixCache(model, max_bytes=unit * 7 + 2 * summary, block_size=4, coalesce_kv=True)
    rows = [[[31, 32, 33, 34, 35, 36, 37]], [[40, 41, 42, 43, 44]], [[31, 32, 33, 34]]]
    prompts = encode_prompts(model.config, rows)
    store.prefill(prompts[0], namespace="a", batch_dense=True)
    packed = collate_prompts(model.config, prompts, device="cpu")
    result = store.prefill(packed, namespace="a", batch_dense=True)
    assert result.usage.matched_tokens == (7, 0, 0)
    assert store.info().evictions > 0
    for i, prompt in enumerate(prompts):
        scores, expected = model.prefill(**prompt)
        _compare(scores, result.logits[i:i+1])
        _compare(visible_row(result.cache, i, expected.length).kv.layers, expected.kv.layers)
    result.cache.kv.layers[0]["key"].zero_()
    fresh = store.prefill(prompts[-1], namespace="a", batch_dense=True)
    _compare(fresh.cache.kv.layers, model.prefill(**prompts[-1])[1].kv.layers)


def test_no_callback_reentry_and_failed_delivery_releases_runner():
    model = _model()
    rows = [[[30, 31]], [[32]]]
    runner = PrefillRunner(model, PrefillLimits(1 << 20))

    def consume(index, logits, cache):
        with pytest.raises(RuntimeError, match="busy"):
            runner.clear()
        with pytest.raises(RuntimeError, match="busy"):
            runner.run(rows, namespace="a")
        raise ArithmeticError("consumer")

    with pytest.raises(ArithmeticError, match="consumer"):
        runner.run(rows, namespace="a", consume=consume)
    assert len(runner.run(rows, namespace="a").requests) == 2
    with pytest.raises(ValueError, match="namespace"):
        runner.run(rows, namespace=" ")
    with torch.autocast("cpu", dtype=torch.bfloat16), pytest.raises(ValueError, match="autocast"):
        runner.run(rows, namespace="a")
    model.train()
    with pytest.raises(ValueError, match="eval"):
        runner.run(rows, namespace="a")


def test_invalid_layout_and_feature_lru_rejected():
    model = _model()
    prompt = dict(input_ids=torch.tensor([[0, 30, 31]]), attention_mask=torch.tensor([[0, 1, 1]]))
    store = MultimodalPrefixCache(model, max_bytes=4096, coalesce_kv=True)
    with pytest.raises(ValueError, match="right padding"):
        store.prefill(prompt, namespace="a", batch_dense=True)
    store = MultimodalPrefixCache(model, max_bytes=4096, max_feature_bytes=1024, coalesce_kv=True)
    with pytest.raises(ValueError, match="coalesced"):
        store.prefill(prompt, namespace="a", batch_dense=True)


@pytest.mark.parametrize("device", DEVICES)
def test_forward_ceiling_keeps_the_replay_batch_intact(device, monkeypatch):
    model = _model(device=device)
    counts = []
    original = model.forward_features

    def observed(*args, **kwargs):
        counts.append(kwargs["input_ids"].numel())
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "forward_features", observed)
    rows = [[[33] * 12], [[34] * 11], [[35] * 9]]
    limits = PrefillLimits(2 << 20)
    runner = PrefillRunner(model, limits, resident_bytes=1 << 20, max_forward_tokens=12)
    with pytest.raises(ValueError, match="max_forward_tokens"):
        runner.run(rows + [[[40] * 13]], namespace="a")
    assert not counts
    first = runner.run(rows, namespace="a")
    assert counts == [12, 11, 9]
    assert first.groups[0].strategy == "bounded_batch"
    assert first.groups[0].padded_tokens == 36
    second = runner.run(rows, namespace="a")
    assert second.first_tokens == first.first_tokens
    assert second.groups[0].strategy == "resident_batch"
    assert len(counts) == 3


def test_cli_emits_strict_report_and_refuses_overwrites(tmp_path):
    target = tmp_path / "report.json"
    args = ["--repeats", "1", "--lengths", "5", "18", "6", "--output", str(target)]
    assert main(args) == 0
    contents = target.read_bytes()
    data = json.loads(contents)
    assert data["schema"] == "coai.prefill.v1"
    assert set(data["measurements"]) == {"fifo_serial", "planned_serial", "planned_batch"}
    for policy in data["measurements"].values():
        assert policy["cold"]["samples"][0]["first_tokens"] == policy["replay"]["samples"][0]["first_tokens"]
    with pytest.raises(SystemExit):
        main(args)
    assert target.read_bytes() == contents
