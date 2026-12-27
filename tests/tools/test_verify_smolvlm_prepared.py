"""Exercise the released SmolVLM prompts with tiny CPU towers and no checkpoint.

https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/tree/d039ab0d4b9311b617e8ffec1d06c8464364aeb3
https://docs.pytorch.org/docs/stable/generated/torch.Tensor.element_size.html
"""

from contextlib import nullcontext
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

import pytest
import torch

from coai import SmolVLMForConditionalGeneration
from coai.inference import PreparedImageInfo


# Use the planning test's independent full forwards with the pinned token IDs.
with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    patch.syspath_prepend(str(Path(__file__).resolve().parent))
    import verify_smolvlm_prepared as tool
    from test_verify_smolvlm_planning import _REFERENCE, _small_checkpoint


def test_offline_replay_changes_only_image_registration(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    model, reference = _small_checkpoint(monkeypatch)
    verified, loads, engines, batches = [], [], [], []
    monkeypatch.setattr(tool.vision, "verify_files", verified.append)

    def load(directory, device):
        loads.append((directory, device))
        return model

    class Observed(tool.ContinuousBatcher):
        def __init__(self, source, limits, **options):
            assert source is model
            engines.append((limits, options))
            super().__init__(source, limits, **options)

    monkeypatch.setattr(SmolVLMForConditionalGeneration, "from_pretrained", load)
    monkeypatch.setattr(tool, "ContinuousBatcher", Observed)
    model.model.vision_model.register_forward_pre_hook(lambda module, args: batches.append(len(args[0])))
    directory = Path("offline")
    report = tool.replay(directory, reference, "cpu", 2)
    assert verified == [directory] and loads == [(directory, "cpu")]
    # Reverse warmup followed by two alternating pairs, without extra probe runs.
    budgets = [options.pop("max_prepared_image_bytes") for _, options in engines]
    assert budgets == [32 << 20, 0, 0, 32 << 20, 32 << 20, 0]
    assert engines == [engines[0]] * 6 and batches == [2] * 6
    limits, options = engines[0]
    assert limits.max_active == 5 and limits.max_kv_bytes == 64 << 20
    assert options == dict(page_size=16, decode_backend="paged", share_prefix_pages=True, plan_on_cpu=True,
                           direct_suffix=True, batch_suffix=True, batch_vision=True, max_vision_batch_images=8,
                           vision_cache_bytes=2 << 20)
    assert report["schema"] == "coai.smolvlm_prepared.v1"
    assert report["revision"] == reference["revision"] and report["sha256"] == reference["sha256"]
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert report["warmup_logits"] == dict(rows=41, vocab_size=model.config.vocab_size, max_abs_error=0.)
    assert report["waves"] == {"cold": "ABCD", "warm": "EFGH"}
    assert set(report["measurements"]) == {"raw", "prepared"}
    json.dumps(report, allow_nan=False)
    for name, method in report["measurements"].items():
        prepared = name == "prepared"
        assert method["prepared_images"] is prepared and "transfers" not in method
        assert "reuse_image_spans" not in method and "fingerprint_bytes" not in method
        assert "share_queued_images" not in method and "queue_bytes" not in method
        assert method["max_prepared_image_bytes"] == (32 << 20 if prepared else 0)
        samples = method["samples"]
        assert len(samples) == 2 and method["max_logprob_error"] < 5e-4
        for key in ("prepare_ms", "total_ms"):
            assert method["median_" + key] == median(s[key] for s in samples)
        for phase in ("cold", "warm"):
            for key in ("submit_ms", "step_ms", "first_step_ms", "elapsed_ms"):
                assert method[phase]["median_" + key] == median(s[phase][key] for s in samples)
        for sample in samples:
            setup = sample["prepare_ms"]
            assert setup > 0 if prepared else setup == 0
            assert sample["total_ms"] == setup + sample["cold"]["elapsed_ms"] + sample["warm"]["elapsed_ms"]
            assert sample["released"]["completed"] == sample["released"]["steps"] == 9
            assert not any(sample["released"][key] for key in
                           ("cancelled", "waiting_bytes", "active_kv_bytes", "used_kv_bytes", "resident_bytes"))
            for request, expected in reference["cases"].items():
                actual = sample["requests"][request]
                assert actual["matched_tokens"] == (128 if expected["color"] else 0)
                assert actual["prompt_tokens"] == expected["prompt_tokens"]
                assert actual["tokens"] == expected["tokens"]
                assert actual["logprobs"] == pytest.approx(expected["logprobs"], abs=5e-4)
            for index, phase in enumerate(("cold", "warm"), 1):
                wave = sample[phase]
                assert wave["submit_ms"] > 0 and wave["step_ms"] > 0
                assert wave["first_step_ms"] == pytest.approx(wave["submit_ms"] + wave["step_ms"])
                assert wave["elapsed_ms"] >= wave["first_step_ms"]
                assert wave["pages"]["suffix_batches"] == index
                assert wave["pages"]["partial_hits"] == wave["pages"]["direct_hits"] == 4 * index
            assert sample["cold"]["vision_delta"] == dict(misses=2, coalesced=2, batches=1, hits=0)
            assert sample["warm"]["vision_delta"] == dict(misses=0, coalesced=0, batches=0, hits=4)
            assert sample["vision"]["images"] == 2 and sample["vision"]["tensor_bytes"] > 0
            assert sample["cleared_vision"]["images"] == sample["cleared_vision"]["tensor_bytes"] == 0
            initial = sample["initial_prepared"]
            count = 2 if prepared else 0
            assert initial["images"] == initial["prepared"] == count
            assert initial["uses"] == initial["released"] == 0 and bool(initial["tensor_bytes"]) == prepared
            assert sample["cold_prepared"] == dict(initial, uses=4 if prepared else 0)
            assert sample["prepared"] == dict(initial, uses=8 if prepared else 0)
            assert sample["cleared_prepared"] == dict(sample["prepared"], images=0, tensor_bytes=0, released=count)


def test_span_replay_changes_only_reuse_and_audits_after_timing(monkeypatch):
    model, reference = _small_checkpoint(monkeypatch)
    verified, engines, clocks, traces = [], [], [], []
    monkeypatch.setattr(tool.vision, "verify_files", verified.append)
    monkeypatch.setattr(SmolVLMForConditionalGeneration, "from_pretrained", lambda directory, device: model)
    profile = tool.profile_prefix

    class Observed(tool.ContinuousBatcher):
        def __init__(self, source, limits, **options):
            assert source is model
            engines.append((limits, options))
            super().__init__(source, limits, **options)

    def clock(device):
        assert device == torch.device("cpu")
        clocks.append(len(engines))
        return len(clocks)

    def audit(device):
        assert device == "cpu"
        traces.append(len(engines))
        return profile(device)

    monkeypatch.setattr(tool, "ContinuousBatcher", Observed)
    monkeypatch.setattr(tool.vision, "_clock", clock)
    monkeypatch.setattr(tool, "profile_prefix", audit)
    directory = Path("offline")
    report = tool.replay(directory, reference, "cpu", 2, compare_spans=True)
    assert verified == [directory]
    # Reverse warmup, alternating timed pairs, then two untimed audits.
    reuse = [options.pop("reuse_image_spans") for _, options in engines]
    assert reuse == [True, False, False, True, True, False, False, True]
    assert engines == [engines[0]] * 8
    assert engines[0][1] == tool._options(torch.device("cpu"), True)
    assert clocks == [index for index in range(1, 7) for _ in range(10)]
    assert traces == [7] * 9 + [8] * 9
    assert report["schema"] == "coai.smolvlm_prepared_spans.v1"
    assert report["warmup_logits"] == dict(rows=41, vocab_size=model.config.vocab_size, max_abs_error=0.)
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert set(report["measurements"]) == {"registered", "spans"}
    json.dumps(report, allow_nan=False)

    # Each input contains a 32 x 32 RGB float32 image and a boolean mask.
    pixels, mask = 3 * 32 * 32 * 4, 32 * 32
    for name, method in report["measurements"].items():
        spans = name == "spans"
        assert method["prepared_images"] and method["reuse_image_spans"] is spans
        assert "share_queued_images" not in method and "queue_bytes" not in method
        assert method["max_prepared_image_bytes"] == 32 << 20
        assert method["median_prepare_ms"] == 1000 and method["median_total_ms"] == 7000
        assert len(method["samples"]) == 2 and method["max_logprob_error"] < 5e-4
        audit = method["fingerprint_bytes"]
        assert set(audit) == {"prepare", "cold", "warm"}
        setup = dict(pixel_values=2 * pixels, pixel_attention_mask=2 * mask)
        if spans:
            setup.update(image=2 * pixels, pixel_mask=2 * mask)
        assert audit["prepare"] == dict(by_kind=setup, media_bytes=sum(setup.values()))
        for phase, names in report["waves"].items():
            assert method[phase] == dict(median_submit_ms=1000, median_step_ms=1000,
                                         median_first_step_ms=2000, median_elapsed_ms=3000)
            tokens = sum(reference["cases"][key]["prompt_tokens"] for key in names)
            kinds = dict(input_ids=8 * tokens, attention_mask=tokens)
            if not spans:
                kinds.update(image=4 * pixels, pixel_mask=4 * mask)
            size = 0 if spans else pixels + mask
            assert audit[phase] == dict(by_kind=kinds, media_bytes=4 * size,
                                        media_bytes_by_request=dict.fromkeys(names, size))
        for sample in method["samples"]:
            assert "fingerprint_bytes" not in sample
            assert sample["total_ms"] == (sample["prepare_ms"] + sample["cold"]["elapsed_ms"]
                                          + sample["warm"]["elapsed_ms"])
            assert sample["cleared_prepared"] == dict(images=0, tensor_bytes=0, max_bytes=32 << 20,
                                                      prepared=2, released=2, uses=8)
            assert sample["cleared_vision"]["tensor_bytes"] == sample["released"]["active_kv_bytes"] == 0
            for key, expected in reference["cases"].items():
                assert sample["requests"][key]["tokens"] == expected["tokens"]
                assert sample["requests"][key]["logprobs"] == pytest.approx(expected["logprobs"], abs=5e-4)
    # The deterministic clock makes even the timing fields identical.
    assert report["measurements"]["registered"]["samples"] == report["measurements"]["spans"]["samples"]


def test_queue_replay_audits_complete_waiting_waves_outside_timing(monkeypatch):
    model, reference = _small_checkpoint(monkeypatch)
    engines, clocks, snapshots = [], [], []
    monkeypatch.setattr(tool.vision, "verify_files", lambda directory: None)
    monkeypatch.setattr(SmolVLMForConditionalGeneration, "from_pretrained", lambda directory, device: model)
    monkeypatch.setattr(tool, "profile_prefix", lambda device: pytest.fail("unexpected fingerprint probe"))

    class Observed(tool.ContinuousBatcher):
        def __init__(self, source, limits, **options):
            engines.append((limits, options))
            super().__init__(source, limits, **options)

        def info(self):
            info = super().info()
            if info.waiting:
                snapshots.append((len(engines), info.steps, info.waiting))
            return info

    def clock(device):
        clocks.append(len(engines))
        return len(clocks)

    monkeypatch.setattr(tool, "ContinuousBatcher", Observed)
    monkeypatch.setattr(tool.vision, "_clock", clock)
    report = tool.replay(Path("offline"), reference, "cpu", 2, compare_queue=True)
    sharing = [options.pop("share_queued_images") for _, options in engines]
    assert sharing == [True, False, False, True, True, False, False, True]
    assert engines == [engines[0]] * 8
    assert engines[0][1] == tool._options(torch.device("cpu"), True, reuse_image_spans=True)
    assert clocks == [index for index in range(1, 7) for _ in range(10)]
    assert snapshots == [(7, 1, 4), (7, 5, 4), (8, 1, 4), (8, 5, 4)]
    assert report["schema"] == "coai.smolvlm_prepared_queue.v1"
    assert report["warmup_logits"] == dict(rows=41, vocab_size=model.config.vocab_size, max_abs_error=0.)
    methods = report["measurements"]
    assert set(methods) == {"private", "shared"}
    assert methods["private"]["samples"] == methods["shared"]["samples"]
    json.dumps(report, allow_nan=False)

    # Registration includes the image's 64 token IDs and mask as well as its RGB data and pixel mask.
    media = 32 * 32 * (3 * 4 + 1)
    registry = 2 * (media + 64 * 9)
    for name, method in methods.items():
        shared = name == "shared"
        assert method["prepared_images"] and method["reuse_image_spans"] and method["share_queued_images"] is shared
        assert method["median_prepare_ms"] == 1000 and method["median_total_ms"] == 7000
        assert "fingerprint_bytes" not in method and set(method["queue_bytes"]) == {"cold", "warm"}
        for phase, names in report["waves"].items():
            tokens = sum(reference["cases"][key]["prompt_tokens"] for key in names)
            waiting = 9 * tokens + (0 if shared else 4 * media)
            queued = dict(requests=4 if shared else 0, references=4 if shared else 0, images=2 if shared else 0,
                          retired_images=0, retired_bytes=0, avoided_bytes=4 * media if shared else 0)
            assert method["queue_bytes"][phase] == dict(waiting_bytes=waiting, prepared_bytes=registry,
                                                       total_bytes=waiting + registry, queued_images=queued)
        for sample in method["samples"]:
            assert "queue_bytes" not in sample and sample["total_ms"] == 7000
            assert sample["released"]["waiting_bytes"] == sample["cleared_prepared"]["tensor_bytes"] == 0
            assert sample["cleared_vision"]["tensor_bytes"] == sample["released"]["active_kv_bytes"] == 0


@pytest.mark.parametrize("reuse,first,last", [(False, {"image": 1}, {}), (True, {}, {"projection": 1})])
def test_audit_rejects_one_incorrect_submission(monkeypatch, reuse, first, last):
    counts = iter([first, first, first, last])

    def audit(device):
        return nullcontext(SimpleNamespace(fingerprint_bytes=dict(input_ids=8, **next(counts))))

    monkeypatch.setattr(tool, "profile_prefix", audit)
    engine = SimpleNamespace(submit=lambda *args, **kwargs: None)
    with pytest.raises(AssertionError, match="media fingerprint bytes for H"):
        tool._audit_submissions(engine, dict.fromkeys("EFGH"), "EFGH", reuse)


def test_pair_rejects_a_score_change_within_reference_tolerance(monkeypatch):
    model, reference = _small_checkpoint(monkeypatch)
    raw = tool._run(model, reference["cases"], False)

    class Drift(tool.ContinuousBatcher):
        def step(self):
            return tuple(replace(e, logprob=e.logprob + 1e-5) if e.request_id == "H" and e.finish_reason else e
                         for e in super().step())

    monkeypatch.setattr(tool, "ContinuousBatcher", Drift)
    prepared = tool._run(model, reference["cases"], True)
    assert prepared["max_logprob_error"] < 5e-4
    with pytest.raises(AssertionError, match="differ for requests"):
        tool._check_pair(raw, prepared)


def test_only_preparation_and_engine_work_are_timed(monkeypatch):
    cases = json.loads(_REFERENCE.read_bytes())["cases"]
    device = torch.device("cpu")
    calls = []
    ticks = iter([1, 3, 10, 11, 13, 16])
    monkeypatch.setattr(tool.vision, "_clock", lambda device: calls.append("sync") or next(ticks))
    monkeypatch.setattr(tool.vision, "_pixels", lambda color: calls.append("input") or color)
    handles = {"red": object(), "blue": object()}

    def prepare(image, *, namespace):
        assert namespace == "colors"
        calls.append(image)
        return handles[image]

    engine = SimpleNamespace(prepare_image=prepare)
    rows, ms = tool._rows(engine, cases, device, True)
    assert calls == ["input", "input", "sync", "red", "blue", "sync"] and ms == 2000
    for name, color in tool.vision._COLORS.items():
        assert rows[name] == [cases[name]["left"], handles[color], cases[name]["right"]]
    calls.clear()
    engine.submit = lambda name, row, **kw: calls.append(name)
    engine.step = lambda: calls.append("step") or [SimpleNamespace(request_id=name) for name in ("parent", *"ABCD")]

    class Events(list):
        def extend(self, step):
            calls.append("collect")
            super().extend(step)

    events = Events()
    wave = tool._wave(engine, rows, "ABCD", device, events)
    assert calls == ["sync", *"ABCD", "sync", "step", "sync", "step", "step", "step", "sync"] + ["collect"] * 4
    assert wave == dict(submit_ms=1000, step_ms=2000, first_step_ms=3000, elapsed_ms=6000)
    calls.clear()
    raw, ms = tool._rows(engine, cases, device, False)
    assert ms == 0 and calls == ["input", "input"] and raw["H"][1] == "red"


@pytest.mark.parametrize("policies", [tool._POLICIES, tool._SPAN_POLICIES, tool._QUEUE_POLICIES])
def test_warmup_detects_a_changed_nonwinning_logit_and_removes_hook(monkeypatch, policies):
    head = torch.nn.Identity()
    model = SimpleNamespace(lm_head=head, config=SimpleNamespace(vocab_size=3))

    def run(source, cases, prepared, **options):
        changed = options.get("share_queued_images", options.get("reuse_image_spans", prepared))
        source.lm_head(torch.tensor([[3., 1., float(changed)]]))

    monkeypatch.setattr(tool, "_run", run)
    with pytest.raises(AssertionError, match="logits differ"):
        tool._warmup(model, {"parent": {"tokens": [0]}}, policies)
    assert not head._forward_hooks


@pytest.mark.parametrize("changes", [dict(uses=7), dict(released=1), dict(images=1), dict(tensor_bytes=1)])
def test_reject_incomplete_accounting_after_clear(changes):
    info = PreparedImageInfo(images=0, tensor_bytes=0, max_bytes=1024, prepared=2, uses=8, released=2)
    engine = SimpleNamespace(prepared_image_info=lambda: replace(info, **changes))
    with pytest.raises(AssertionError, match="prepared image accounting"):
        tool._prepared_info(engine, True, 8, cleared=True)


def test_warm_token_failure_still_releases_both_caches(monkeypatch):
    model, reference = _small_checkpoint(monkeypatch)
    reference["cases"]["H"]["tokens"][-1] ^= 1
    cleared = []

    class Observed(tool.ContinuousBatcher):
        def clear_namespace(self, namespace):
            count = super().clear_namespace(namespace)
            info = self.prepared_image_info()
            cleared.append((namespace, info.uses, info.released, info.tensor_bytes, self.vision_info().tensor_bytes))
            return count

    monkeypatch.setattr(tool, "ContinuousBatcher", Observed)
    with pytest.raises(AssertionError, match="for H"):
        tool._run(model, reference["cases"], True)
    assert cleared == [("colors", 8, 2, 0, 0)]


def test_reject_invalid_reference_and_repeats_before_loading(monkeypatch):
    monkeypatch.setattr(tool.vision, "verify_files", lambda directory: pytest.fail("unexpected checkpoint access"))
    reference = json.loads(_REFERENCE.read_bytes())
    with pytest.raises(TypeError):
        tool.replay(Path("offline"), reference, "cpu", 1, True)
    with pytest.raises(ValueError, match="positive repeats"):
        tool.replay(Path("offline"), reference, "cpu", 0)
    with pytest.raises(ValueError, match="mutually exclusive"):
        tool.replay(Path("offline"), reference, "cpu", 1, compare_spans=True, compare_queue=True)
    reference["cases"]["H"]["left"][127] += 1
    with pytest.raises(ValueError, match="Invalid reference case H"):
        tool.replay(Path("offline"), reference, "cpu", 1)


@pytest.mark.parametrize("flags,options", [([], {}), (["--compare-spans"], {"compare_spans": True}),
                                          (["--compare-queue"], {"compare_queue": True})])
def test_cli_requires_valid_arguments_and_exclusive_output(monkeypatch, flags, options):
    args = ["offline", "--reference", str(_REFERENCE)]
    output = Path("offline") / "fresh.json"
    for invalid in (["offline", "--output", str(output)], [*args, "--output", str(output), "--repeats", "0"],
                    [*args, "--output", str(output), "--compare-spans", "--compare-queue"],
                    [*args, "--output", str(_REFERENCE)]):
        with pytest.raises(SystemExit) as error:
            tool.main([*invalid, *flags])
        assert error.value.code == 2

    stream = StringIO()
    original = Path.open

    def open_path(path, mode="r", **kwargs):
        if path == _REFERENCE:
            return original(path, mode, **kwargs)
        assert path == output and mode == "x" and kwargs["encoding"] == "utf-8"
        return nullcontext(stream)

    monkeypatch.setattr(Path, "open", open_path)
    monkeypatch.setattr(tool, "replay", lambda directory, reference, device, repeats, **kwargs:
                        [str(directory), reference["schema"], device, repeats, kwargs])
    tool.main([*args, *flags, "--device", "cpu", "--repeats", "5", "--output", str(output)])
    assert json.loads(stream.getvalue()) == ["offline", tool.vision._SCHEMA, "cpu", 5, options]
