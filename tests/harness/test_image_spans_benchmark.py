"""CPU coverage for multi-image replays, timing boundaries and fingerprint audits.

https://docs.pytorch.org/docs/stable/benchmark_utils.html
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

from contextlib import contextmanager
from dataclasses import replace
import json
from statistics import median

import pytest
import torch

from coai.harness import image_spans as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"seed": True}, {"seed": 2**64},
    {"length": 0}, {"length": 4097}, {"page_size": False}, {"length": 6, "page_size": 7},
    {"steps": 0}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_image_spans(**options)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_paired_questions_and_fingerprint_bytes(family):
    report = harness.benchmark_image_spans(family, length=61, steps=2, repeats=1)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.image_spans.v1" and report["synthetic"]
    assert report["family"] == family and report["device"] == "cpu" and report["gpu"] is None
    assert report["images"] == 10 and report["unique_images"] == 2
    assert (report["image_shapes"][0] != report["image_shapes"][1]) == (family != "llava")
    assert report["max_logprob_error"] == {"prepared": 0., "spans": 0.}
    methods = report["measurements"]
    assert list(methods) == ["prepared", "spans"]
    reference, = methods["prepared"]["samples"]
    widths = report["prompt_tokens"]
    units = 4 if family in ("llama4", "internvl") else 2
    assert sum(report["projection_units"]) == units
    for name, method in methods.items():
        reuse = name == "spans"
        assert method["reuse_image_spans"] is reuse
        assert method["decode_backend"] == "paged" and method["plan_on_cpu"] and method["share_prefix_pages"]
        assert method["batch_vision"] and method["batch_suffix"] and method["direct_suffix"]
        pair, = method["samples"]
        setup = pair["prepared_before"]
        assert setup["images"] == setup["prepared"] == 2 and setup["uses"] == setup["released"] == 0
        assert 0 < setup["tensor_bytes"] <= setup["max_bytes"] == method["max_prepared_image_bytes"] == 32 << 20
        cold = pair["cold"]["vision"]
        assert cold["misses"] == cold["images"] == cold["peak_batch_images"] == units
        assert cold["coalesced"] == cold["batches"] == 1 and cold["hits"] == 4 * units - 1
        assert 0 < cold["tensor_bytes"] <= cold["max_bytes"] == method["vision_cache_bytes"]
        assert pair["warm"]["vision_before"] == cold
        assert pair["warm"]["vision"] == {**cold, "hits": cold["hits"] + 5 * units}
        audit = report["fingerprint_audit"][name]
        assert audit["prepare"]["fingerprint_bytes"]["pixel_values"] > 0
        for i, phase in enumerate(("cold", "warm"), 1):
            burst = pair[phase]
            assert burst["requests"] == reference[phase]["requests"]
            assert burst["prepared"] == {**setup, "uses": 10 * i}
            assert burst["generated_tokens"] == 12 and burst["completed"] == 4 * i
            assert burst["prefill_strategy"] == "packed_suffix" and burst["matched_tokens"] == 56
            assert burst["computed_tokens"] == sum(widths.values()) - 3 * 56
            assert burst["first_pages"]["borrowed_pages"] == 24
            end = burst["end_pages"]
            assert end["logical_pages"] == end["idle_pages"] == 0
            assert end["suffix_batches"] == end["cold_forwards"] == i
            assert end["direct_hits"] == end["partial_hits"] == end["suffix_rows"] == 3 * i
            for key, row in burst["requests"].items():
                assert row["matched_tokens"] == [0 if key == "q0" else 56] * 3
                assert len(row["tokens"]) == len(row["logprobs"]) == 3
            submit = audit[phase]["submit"]
            counts = submit["fingerprint_bytes"]
            assert counts["input_ids"] == sum(widths.values()) * 8 and counts["attention_mask"] == sum(widths.values())
            media = ("image", "projection", "pixel_mask", "pixel_values", "pixel_attention_mask")
            assert submit["media_bytes"] == sum(counts.get(k, 0) for k in media)
            assert audit[phase]["step"]["media_bytes"] == audit[phase]["decode"]["media_bytes"] == 0
            if reuse:
                assert submit["media_bytes"] == 0
            else:
                assert counts["pixel_values"] > 0 and counts.get("image", counts.get("projection")) > 0
                if family in ("idefics3", "smolvlm"):
                    assert counts["pixel_mask"] == counts["pixel_attention_mask"] == 10 * 16 * 16
                    assert submit["media_bytes"] == 2 * 10 * 16 * 16 * (3 * 4 + 1)
        assert pair["prepared_after_clear"] == {
            **pair["warm"]["prepared"], "images": 0, "tensor_bytes": 0, "released": 2,
        }
        assert pair["vision_after_clear"] == {**pair["warm"]["vision"], "images": 0, "tensor_bytes": 0}


def test_alternating_fresh_engines_shifted_handles_and_separate_audits(monkeypatch):
    runs, clocks, probes = [], [], []
    ticks = 0
    profile = harness.profile_prefix

    @contextmanager
    def probe(device):
        assert device == "cpu"
        start = ticks
        with profile(device) as trace:
            yield trace
        probes.append((len(runs), ticks - start))

    class Observed(harness.ContinuousBatcher):
        def __init__(self, model, limits, **kwargs):
            super().__init__(model, limits, **kwargs)
            self.options, self.handles, self.rows = kwargs, [], []
            runs.append(self)
            self.mark()

        def mark(self):
            nonlocal ticks
            ticks += len(runs)

        def prepare_image(self, image, **kwargs):
            self.mark()
            handle = super().prepare_image(image, **kwargs)
            self.handles.append(handle)
            return handle

        def submit(self, request_id, row, **kwargs):
            self.mark()
            self.rows.append((request_id, row))
            return super().submit(request_id, row, **kwargs)

        def step(self):
            self.mark()
            return super().step()

        def page_info(self):
            nonlocal ticks
            ticks += 1000  # Expose accidental inclusion of page snapshots in timings.
            return super().page_info()

    def clock(device):
        assert device.type == "cpu"
        clocks.append(ticks)
        return ticks / 1000

    monkeypatch.setattr(harness, "ContinuousBatcher", Observed)
    monkeypatch.setattr(harness, "profile_prefix", probe)
    monkeypatch.setattr(harness, "_clock", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_image_spans(length=21, steps=1, repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [r.options["reuse_image_spans"] for r in runs] == [False, True, False, True, True, False, False, True]
    factors = (1, 2, 4, 1, 1, 4, 1, 1)
    assert probes == [(i, i * factor) for i in (7, 8) for factor in factors]
    assert [b - a for a, b in zip(clocks[::2], clocks[1::2], strict=True)] == [
        i * factor for i in range(3, 7) for factor in factors
    ]
    for engine in runs:
        assert engine.model is runs[0].model and engine.limits == runs[0].limits
        assert engine.options == {**runs[0].options, "reuse_image_spans": engine.options["reuse_image_spans"]}
        assert len(set(engine.handles)) == 2 and len(engine.rows) == 8
        assert len({row[0][21] for _, row in engine.rows}) == 8
        for phase, rows in (("cold", engine.rows[:4]), ("warm", engine.rows[4:])):
            assert len({len(row[0]) for _, row in rows}) == 4
            orders = []
            for key, row in rows:
                assert row[0][:21] == runs[0].rows[0][1][0][:21]
                assert set(row[1::2]) == set(engine.handles)
                orders.append([engine.handles.index(handle) for handle in row[1::2]])
                assert orders[-1] == report["image_order"][key]
                assert len(row[0]) == report["media_starts"][phase][key][0]
            assert orders == [[0, 1, 0], [1, 0], [0, 1], [1, 0, 1]]
    for name, order in (("prepared", (3, 6)), ("spans", (4, 5))):
        method = report["measurements"][name]
        samples, medians = method["samples"], method["medians"]
        for key, factor in (("engine_ms", 1), ("prepare_ms", 2), ("setup_ms", 3), ("total_ms", 15)):
            values = [sample[key] for sample in samples]
            assert values == pytest.approx([factor * i for i in order])
            assert medians[key] == median(values)
        for phase in ("cold", "warm"):
            for key, factor in (("submit_ms", 4), ("step_ms", 1), ("decode_ms", 1), ("elapsed_ms", 6)):
                values = [sample[phase][key] for sample in samples]
                assert values == pytest.approx([factor * i for i in order])
                assert medians[phase][key] == median(values)


@pytest.mark.parametrize("call, field", [(4, "tokens"), (5, "logprobs"), (12, "logprobs")])
def test_exact_output_drift_in_warmup_timing_or_audit_fails(monkeypatch, call, field):
    burst = harness._burst
    calls = 0

    def corrupt(*args, **kwargs):
        nonlocal calls
        result = burst(*args, **kwargs)
        calls += 1
        if calls == call:
            result["requests"]["q2"][field][-1] += 1 if field == "tokens" else 1e-10
        return result

    monkeypatch.setattr(harness, "_burst", corrupt)
    with pytest.raises(AssertionError, match="request q2"):
        harness.benchmark_image_spans(length=21, steps=1, repeats=1)


def test_rehashed_native_mask_fails(monkeypatch):
    profile = harness.profile_prefix

    @contextmanager
    def inject(device):
        with profile(device) as trace:
            yield trace
        if "input_ids" in trace.fingerprint_bytes:
            trace.fingerprint_bytes["pixel_mask"] = 1

    monkeypatch.setattr(harness, "profile_prefix", inject)
    with pytest.raises(AssertionError, match="media fingerprinting during spans"):
        harness.benchmark_image_spans("idefics3", length=21, steps=1, repeats=1)


@pytest.mark.parametrize("fault", ["use", "cleanup"])
def test_handle_accounting_and_cleanup_failures(monkeypatch, fault):
    class Broken(harness.ContinuousBatcher):
        def prepared_image_info(self):
            info = super().prepared_image_info()
            if fault == "use" and info.uses:
                return replace(info, uses=info.uses + 1)
            if fault == "cleanup" and info.released:
                return replace(info, images=1)
            return info

    monkeypatch.setattr(harness, "ContinuousBatcher", Broken)
    with pytest.raises(AssertionError, match=fault):
        harness.benchmark_image_spans(length=21, steps=1, repeats=1)


@pytest.mark.parametrize("reuse", [False, True])
def test_maximum_shared_text_fits_before_page_sharing(reuse):
    model, limits, images, rows, widths, _, _ = harness._prepare("llava_next", torch.device("cpu"), 4096, 3, 7, 314)
    assert max(widths.values()) + 3 <= model.config.text_config.max_position_embeddings
    assert sum(widths.values()) <= limits.max_prefill_tokens
    assert sum(width + 3 for width in widths.values()) <= limits.max_decode_tokens
    pages = sum((width + 3 + 6) // 7 for width in widths.values())
    assert pages * 7 * harness.kv_bytes_per_token(model) <= limits.max_kv_bytes
    engine = harness.ContinuousBatcher(
        model, limits, decode_backend="paged", page_size=7, plan_on_cpu=True, share_prefix_pages=True,
        direct_suffix=True, batch_suffix=True, batch_vision=True, vision_cache_bytes=1 << 20,
        max_prepared_image_bytes=32 << 20, reuse_image_spans=reuse,
    )
    handles = [engine.prepare_image(image, namespace="bench") for image in images]
    for key, parts in rows["cold"].items():
        row = [handles[p] if isinstance(p, int) else p for p in parts]
        engine.submit(key, row, namespace="bench", max_new_tokens=4, stop_token_ids=())
    assert engine.info().waiting == len(widths)
    assert 0 < engine.info().waiting_bytes <= limits.max_waiting_bytes
    assert engine.clear_namespace("bench") == len(widths)
    assert engine.idle and not engine.prepared_image_info().tensor_bytes


def test_cli_strict_json_exclusive_output_and_threads(tmp_path, capsys, monkeypatch):
    path = tmp_path / "trace.json"
    args = ["--family", "qwen2_5_vl", "--device", "cpu", "--length", "1", "--page-size", "1",
            "--steps", "1", "--repeats", "1", "--seed", "-1", "--output", str(path)]
    threads = torch.get_num_threads()
    assert harness.main(args) == 0
    assert torch.get_num_threads() == threads
    data = path.read_bytes()
    report = json.loads(data)
    assert json.loads(capsys.readouterr().out) == report
    assert report["family"] == "qwen2_5_vl" and report["question_length"] == 1
    assert report["steps"] == report["page_size"] == report["threads"] == report["repeats"] == 1
    assert report["seed"] == -1
    for bad in (args, ["--length", "0"], ["--rep", "1"]):
        with pytest.raises(SystemExit) as error:
            harness.main(bad)
        assert error.value.code == 2 and path.read_bytes() == data
    monkeypatch.setattr(harness, "benchmark_image_spans", lambda **kwargs: {"score": float("nan")})
    invalid = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        harness.main(["--output", str(invalid)])
    assert error.value.code == 2 and not invalid.exists()
    assert torch.get_num_threads() == threads
