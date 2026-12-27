"""CPU checks for registration, queue ownership and submission-only audits.

https://docs.pytorch.org/docs/stable/benchmark_utils.html
https://docs.vllm.ai/en/latest/design/mm_processing/
"""

from contextlib import contextmanager
import json
from statistics import median

import pytest
import torch

from coai.harness import image_planning as harness


@pytest.mark.parametrize("options", [
    {"family": "unknown"}, {"device": "meta"}, {"seed": True}, {"seed": 2**64},
    {"dtype": "int8"}, {"dtype": []},
    {"length": 0}, {"length": 4097}, {"length": 6, "page_size": 7}, {"page_size": False},
    {"steps": 0}, {"repeats": True}, {"repeats": -1},
])
def test_invalid_arguments(options):
    with pytest.raises(ValueError):
        harness.benchmark_image_planning(**options)


@pytest.mark.parametrize("family", harness.PREFILL_FAMILIES)
def test_private_and_shared_queues_match_native_payloads_and_decode(family):
    report = harness.benchmark_image_planning(family, length=61, steps=2, repeats=1)
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert report["schema"] == "coai.image_planning.v1" and report["synthetic"]
    assert report["family"] == family and report["device"] == "cpu" and report["gpu"] is None
    assert report["images"] == 10 and report["unique_images"] == 2
    wide, tall = report["image_shapes"]
    assert tall == [wide[0], wide[2], wide[1]]
    assert (wide[2] > wide[1]) == (family != "llava")
    assert report["max_logprob_error"] == {"private": 0., "shared": 0.}
    methods = report["measurements"]
    assert list(methods) == ["private", "shared"]
    private, = methods["private"]["samples"]
    shared, = methods["shared"]["samples"]
    widths = report["prompt_tokens"]
    for name, method in methods.items():
        assert method["share_queued_images"] is (name == "shared")
        assert method["decode_backend"] == "paged" and method["plan_on_cpu"] and method["share_prefix_pages"]
        assert method["reuse_image_spans"] and method["batch_vision"] and method["batch_suffix"]
        sample, = method["samples"]
        assert sample["generated_tokens"] == 12 and sample["completed"] == 4 and not sample["cancelled"]
        assert sample["prefill_strategy"] == "packed_suffix" and sample["matched_tokens"] == 56
        assert sample["computed_tokens"] == sum(widths.values()) - 3 * 56
        assert sample["first_pages"]["borrowed_pages"] == 24
        assert sample["end_pages"]["logical_pages"] == sample["end_pages"]["idle_pages"] == 0
        assert sample["vision"]["misses"] == sum(report["projection_units"])
        for key in ("requests", "first_pages", "end_pages", "vision", "prepared"):
            assert sample[key] == private[key]
        for key, row in sample["requests"].items():
            assert row["matched_tokens"] == [0 if key == "q0" else 56] * 3
            assert len(row["tokens"]) == len(row["logprobs"]) == 3
        prepared = sample["prepared"]
        assert prepared["prepared"] == prepared["images"] == 2 and prepared["uses"] == 10
        assert sample["retained_host_bytes"] == sample["waiting_bytes"] + prepared["tensor_bytes"]
        assert sample["prepared_after_clear"] == {**prepared, "images": 0, "tensor_bytes": 0, "released": 2}

    # Both orientations occur in every row. These are per-occurrence
    # native payloads including the pixel mask, grid or image size tensor.
    tile = 3 * 16 * 16 * 4
    if family in ("mistral3", "ministral3_vl"):
        unit = 3 * 32 * 32 * 4 + 2 * 8
    elif family in ("qwen2_5_vl", "qwen3_vl"):
        unit = 32 * 96 * 4 + 3 * 8
    elif family in ("idefics3", "smolvlm"):
        unit = tile + 16 * 16
    elif family == "llava_next":
        unit = 3 * tile + 2 * 8
    elif family == "llava":
        unit = tile
    else:
        unit = 3 * tile
    assert shared["waiting_bytes"] == sum(widths.values()) * 9
    assert private["waiting_bytes"] - shared["waiting_bytes"] == 10 * unit
    assert not any(private["queued"].values())
    assert shared["queued"] == {
        "requests": 4, "references": 10, "images": 2, "retired_bytes": 0,
        "retired_images": 0, "avoided_bytes": 10 * unit,
    }
    assert report["assembly_audit"] == {
        "private": {"media_assembly_bytes": 10 * unit, "media_assembly_peak": 3 * unit},
        "shared": {"media_assembly_bytes": 0, "media_assembly_peak": 0},
    }


def test_paired_order_determinism_and_timing_boundaries(monkeypatch):
    engines, clocks, audits = [], [], []
    ticks = 0
    profile = harness.profile_prefix

    @contextmanager
    def probe(device):
        assert device == "cpu"
        start = ticks
        with profile(device) as trace:
            yield trace
        audits.append((len(engines), ticks - start))

    class Observed(harness.ContinuousBatcher):
        def __init__(self, model, limits, **options):
            super().__init__(model, limits, **options)
            self.options, self.handles, self.rows = options, [], []
            engines.append(self)
            self.mark(1000)

        def mark(self, factor=1):
            nonlocal ticks
            ticks += factor * len(engines)

        def prepare_image(self, image, **kwargs):
            self.mark()
            handle = super().prepare_image(image, **kwargs)
            self.handles.append(handle)
            return handle

        def submit(self, request_id, row, **kwargs):
            self.mark()
            self.rows.append(row)
            return super().submit(request_id, row, **kwargs)

        def step(self):
            self.mark()
            return super().step()

        def queued_image_info(self):
            self.mark(1000)
            return super().queued_image_info()

        def page_info(self):
            self.mark(1000)
            return super().page_info()

    def clock(device):
        assert device.type == "cpu"
        clocks.append(ticks)
        return ticks / 1000

    monkeypatch.setattr(harness, "ContinuousBatcher", Observed)
    monkeypatch.setattr(harness, "profile_prefix", probe)
    monkeypatch.setattr(harness, "_clock", clock)
    state = torch.get_rng_state()
    report = harness.benchmark_image_planning(length=21, steps=2, repeats=2)
    assert torch.equal(state, torch.get_rng_state())
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert [e.options["share_queued_images"] for e in engines] == [False, True, False, True, True, False, False, True]
    assert audits == [(7, 28), (8, 32)]
    assert [b - a for a, b in zip(clocks[::2], clocks[1::2], strict=True)] == [
        i * factor for i in range(3, 7) for factor in (2, 4, 1, 2)
    ]
    for engine in engines:
        assert engine.model is engines[0].model and engine.limits == engines[0].limits
        assert engine.options == {**engines[0].options, "share_queued_images": engine.options["share_queued_images"]}
        assert len(set(engine.handles)) == 2 and len(engine.rows) == 4
        assert len({row[0][21] for row in engine.rows}) == 4
        assert all(row[0][:21] == engines[0].rows[0][0][:21] for row in engine.rows)
        orders = [[engine.handles.index(h) for h in row[1::2]] for row in engine.rows]
        assert orders == list(report["image_order"].values()) == [[0, 1, 0], [1, 0], [0, 1], [1, 0, 1]]
    for name, order in (("private", (3, 6)), ("shared", (4, 5))):
        method = report["measurements"][name]
        for key, factor in (("prepare_ms", 2), ("submit_ms", 4), ("step_ms", 1), ("decode_ms", 2), ("total_ms", 9)):
            values = [sample[key] for sample in method["samples"]]
            assert values == pytest.approx([factor * i for i in order])
            assert method["medians"][key] == median(values)


@pytest.mark.parametrize("call, field", [(2, "tokens"), (3, "logprobs"), (6, "logprobs")])
def test_drift_in_warmup_sample_or_audit_fails(monkeypatch, call, field):
    requests = harness._requests
    calls = 0

    def corrupt(*args):
        nonlocal calls
        result = requests(*args)
        calls += 1
        if calls == call:
            result["q2"][field][-1] += 1 if field == "tokens" else 1e-10
        return result

    monkeypatch.setattr(harness, "_requests", corrupt)
    with pytest.raises(AssertionError, match="request q2"):
        harness.benchmark_image_planning(length=21, steps=1, repeats=1)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("field", ["media_assembly_bytes", "media_assembly_peak"])
def test_incorrect_submission_audit_fails(monkeypatch, shared, field):
    profile = harness.profile_prefix

    @contextmanager
    def corrupt(device):
        with profile(device) as trace:
            yield trace
        if (trace.media_assembly_bytes == 0) == shared:
            setattr(trace, field, 1 if shared else 0)

    monkeypatch.setattr(harness, "profile_prefix", corrupt)
    with pytest.raises(AssertionError, match=f"media assembly for share_queued_images={shared}"):
        harness.benchmark_image_planning(length=21, steps=1, repeats=1)


def test_bfloat16_budget_tracks_model_precision():
    full, half = (harness._prepare("mistral3", torch.device("cpu"), 40, 3, 7, 314, dtype)
                  for dtype in (torch.float32, torch.bfloat16))
    assert half.limits.max_kv_bytes * 2 == full.limits.max_kv_bytes
    assert full.registry_bytes == half.registry_bytes and full.media_bytes == half.media_bytes
    assert half.model.embedding.weight.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_llama4_native_precision_policy_is_preserved(dtype):
    if dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    result = harness.benchmark_image_planning("llama4", device="cuda", dtype=dtype,
                                              length=257, page_size=16, steps=4, repeats=1)
    assert result["dtype"] == "torch." + dtype
    for policy in result["measurements"].values():
        row, = policy["samples"]
        assert row["first_pages"]["direct_hits"] == 3
        assert row["matched_tokens"] == 256
        assert row["prefill_strategy"] == ("shared_pages" if dtype == "bfloat16" else "packed_suffix")
        assert row["vision"]["batches"] == (row["vision"]["misses"] if dtype == "bfloat16" else 1)


def test_longest_prefix_fits_before_sharing():
    work = harness._prepare("llava_next", torch.device("cpu"), 4096, 3, 7, 314)
    assert max(work.widths.values()) + 3 <= work.model.config.text_config.max_position_embeddings
    assert sum(work.widths.values()) <= work.limits.max_prefill_tokens
    assert sum(w + 3 for w in work.widths.values()) <= work.limits.max_decode_tokens
    pages = sum((w + 3 + 6) // 7 for w in work.widths.values())
    assert pages * 7 * harness.kv_bytes_per_token(work.model) <= work.limits.max_kv_bytes


def test_cli_strict_json_exclusive_output_and_threads(tmp_path, capsys, monkeypatch):
    path = tmp_path / "planning.json"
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
    monkeypatch.setattr(harness, "benchmark_image_planning", lambda **kwargs: {"score": float("nan")})
    invalid = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        harness.main(["--output", str(invalid)])
    assert error.value.code == 2 and not invalid.exists()
    assert torch.get_num_threads() == threads
