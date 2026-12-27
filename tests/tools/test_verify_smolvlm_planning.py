"""Exercise both planning policies offline with the frozen SmolVLM prompts."""

import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

import pytest
import torch

from coai import SmolVLMConfig, SmolVLMForConditionalGeneration
from coai.generation.prefill_inputs import encode_prompts


_ROOT = Path(__file__).resolve().parents[2]
_REFERENCE = _ROOT / "docs/benchmarks/smolvlm-vision-reference.json"
with pytest.MonkeyPatch.context() as patch:
    patch.syspath_prepend(str(_ROOT / "tools"))
    import verify_smolvlm_planning as tool


@torch.no_grad()
def _small_checkpoint(monkeypatch):
    """Keep the released vocabulary and 64 image positions on two small towers."""
    reference = json.loads(_REFERENCE.read_bytes())
    released = SmolVLMConfig.released()
    config = SmolVLMConfig(vision_config=dict(image_size=32, patch_size=2),
                           text_config=dict(vocab_size=released.vocab_size), image_token_id=released.image_token_id)
    model = SmolVLMForConditionalGeneration(config).eval()
    red = torch.full((3, 32, 32), -1.)
    red[0] = 1.
    monkeypatch.setattr(tool.vision, "_image", red.clone)
    # Score each prompt independently, without page sharing or projection reuse.
    for case in reference["cases"].values():
        prompt, = encode_prompts(config, [tool.vision._row(case)])
        scores, state = model.prefill(**prompt)
        for index in range(len(case["tokens"])):
            scores[:, list(config.media_ids)] = -torch.inf
            score, token = scores.log_softmax(-1).max(-1)
            case["tokens"][index] = token.item()
            case["logprobs"][index] = score.item()
            if index + 1 < len(case["tokens"]):
                logits, state = model.decode(token[:, None], state)
                scores = logits[:, -1]
    return model, reference


def test_replay_reuses_one_model_with_fresh_engines_and_separate_probes(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "transformers", None)
    monkeypatch.setitem(sys.modules, "tokenizers", None)
    model, reference = _small_checkpoint(monkeypatch)
    verified, loads, policies, batches = [], [], [], []
    monkeypatch.setattr(tool.vision, "verify_files", verified.append)

    def load(directory, device):
        loads.append((directory, device))
        return model

    def create_engine(source, limits, **options):
        assert source is model
        assert options["share_prefix_pages"] and options["direct_suffix"] and options["batch_suffix"]
        assert options["batch_vision"] and options["vision_cache_bytes"] == 2 << 20
        policies.append(options["plan_on_cpu"])
        return original(source, limits, **options)

    original = tool.ContinuousBatcher
    monkeypatch.setattr(tool, "ContinuousBatcher", create_engine)
    monkeypatch.setattr(SmolVLMForConditionalGeneration, "from_pretrained", load)
    model.model.vision_model.register_forward_pre_hook(lambda module, args: batches.append(len(args[0])))
    report = tool.replay(tmp_path, reference, "cpu", 2)
    assert verified == [tmp_path] and loads == [(tmp_path, "cpu")]
    # Reverse warmup, two alternating repetitions, then one probe per method.
    assert policies == [True, False, False, True, True, False, False, True]
    assert batches == [2] * len(policies)
    assert report["schema"] == "coai.smolvlm_planning.v1"
    assert report["revision"] == reference["revision"] and report["sha256"] == reference["sha256"]
    assert report["warmup"] == 1 and report["repeats"] == 2
    assert report["waves"] == {"cold": "ABCD", "warm": "EFGH"}
    assert set(report["measurements"]) == {"device", "host"}
    for name, method in report["measurements"].items():
        assert method["plan_on_cpu"] is (name == "host")
        assert method["batch_vision"] and method["vision_cache_bytes"] == 2 << 20
        samples = method["samples"]
        assert len(samples) == 2 and method["max_logprob_error"] == max(s["max_logprob_error"] for s in samples)
        zero = dict(h2d_bytes=0, d2h_bytes=0, h2d_calls=0, d2h_calls=0)
        assert method["transfers"] == {phase: dict(submit=zero, step=zero) for phase in ("cold", "warm")}
        for phase in ("cold", "warm"):
            for key in ("submit_ms", "step_ms", "first_step_ms", "elapsed_ms"):
                assert method[phase]["median_" + key] == median(s[phase][key] for s in samples)
        for sample in samples:
            assert sample["released"]["completed"] == 9 and not sample["released"]["cancelled"]
            assert not any(sample["released"][key] for key in
                           ("waiting_bytes", "active_kv_bytes", "used_kv_bytes", "resident_bytes"))
            assert sample["max_logprob_error"] < 5e-4
            assert sample["requests"].keys() == reference["cases"].keys()
            for request, expected in reference["cases"].items():
                row = sample["requests"][request]
                assert row["matched_tokens"] == (0 if request == "parent" else 128)
                assert row["tokens"] == expected["tokens"]
                assert row["logprobs"] == pytest.approx(expected["logprobs"], abs=5e-4)
            for i, phase in enumerate(("cold", "warm"), 1):
                wave = sample[phase]
                assert wave["submit_ms"] > 0 and wave["step_ms"] > 0
                assert wave["submit_ms"] + wave["step_ms"] == pytest.approx(wave["first_step_ms"])
                assert wave["first_step_ms"] <= wave["elapsed_ms"]
                assert wave["pages"]["suffix_batches"] == i
                assert wave["pages"]["direct_hits"] == wave["pages"]["suffix_rows"] == 4 * i
                assert wave["first_incremental_peak_bytes"] is wave["incremental_peak_bytes"] is None
            assert sample["cold"]["vision_delta"] == dict(misses=2, coalesced=2, batches=1, hits=0)
            assert sample["warm"]["vision_delta"] == dict(misses=0, coalesced=0, batches=0, hits=4)
            assert sample["vision"]["images"] == 2 and sample["vision"]["tensor_bytes"] > 0
            assert sample["cleared_vision"]["images"] == sample["cleared_vision"]["tensor_bytes"] == 0


def test_synchronized_boundaries_and_probes_cover_the_same_operations(monkeypatch):
    calls = []
    rows = {name: [] for name in "ABCD"}
    events = [SimpleNamespace(request_id=name) for name in ("parent", *rows)]
    engine = SimpleNamespace(submit=lambda name, row, **kw: calls.append(name),
                             step=lambda: calls.append("step") or events)
    ticks = iter([10, 11, 13, 16])
    monkeypatch.setattr(tool.vision, "_clock", lambda device: calls.append("sync") or next(ticks))
    wave = tool._wave(engine, rows, "ABCD", torch.device("cpu"), [], probe=False, plan_on_cpu=False)
    assert calls == ["sync", *"ABCD", "sync", "step", "sync", "step", "step", "step", "sync"]
    assert wave["submit_ms"] == 1000 and wave["step_ms"] == 2000
    assert wave["first_step_ms"] == 3000 and wave["elapsed_ms"] == 6000

    submit = dict(h2d_calls=4, h2d_bytes=16, d2h_calls=0, d2h_bytes=0)
    step = dict(h2d_calls=1, h2d_bytes=8, d2h_calls=1, d2h_bytes=4)

    class Probe:
        def __enter__(self):
            self.start = len(calls)
            return self

        def __exit__(self, *exc):
            self.operations = calls[self.start:]

        def report(self):
            assert self.operations in (list("ABCD"), ["step"])
            return submit.copy() if self.operations == list("ABCD") else step.copy()

    monkeypatch.setattr(tool, "TransferProbe", Probe)
    calls.clear()
    # A device descriptor and a fake engine exercise the CUDA contract on CPU.
    device = torch.device("cuda")
    transfers = tool._wave(engine, rows, "ABCD", device, [], probe=True, plan_on_cpu=False)
    assert calls == [*"ABCD", "step", "step", "step", "step"]
    assert transfers == dict(submit=submit, step=step)
    submit.update(h2d_calls=0, h2d_bytes=0)
    transfers = tool._wave(engine, rows, "ABCD", device, [], probe=True, plan_on_cpu=True)
    assert transfers == dict(submit=submit, step=step)
    for field in submit:
        submit[field] = 1
        with pytest.raises(AssertionError, match="during submit"):
            tool._wave(engine, rows, "ABCD", device, [], probe=True, plan_on_cpu=True)
        submit[field] = 0


def test_probe_checks_warm_tokens_and_clears_cache_on_failure(monkeypatch):
    model, reference = _small_checkpoint(monkeypatch)
    reference["cases"]["H"]["tokens"][-1] ^= 1
    cleared = []

    class Observed(tool.ContinuousBatcher):
        def clear_namespace(self, namespace):
            count = super().clear_namespace(namespace)
            cleared.append((namespace, self.vision_info().tensor_bytes))
            return count

    monkeypatch.setattr(tool, "ContinuousBatcher", Observed)
    with pytest.raises(AssertionError, match="for H"):
        tool._run(model, reference["cases"], True, probe=True)
    assert cleared == [("colors", 0)]


def test_invalid_reference_rejected_before_checkpoint_access(tmp_path):
    reference = json.loads(_REFERENCE.read_bytes())
    reference["cases"]["H"]["left"][127] += 1
    with pytest.raises(ValueError, match="Invalid reference case H"):
        tool.replay(tmp_path, reference, "cpu", 1)


def test_cli_requires_reference_positive_repeats_and_fresh_output(tmp_path):
    output = tmp_path / "report.json"
    args = [str(tmp_path), "--reference", str(_REFERENCE)]
    for options in ([str(tmp_path), "--output", str(output)],
                    [*args, "--output", str(output), "--repeats", "0"],
                    [*args, "--output", str(tmp_path)]):
        with pytest.raises(SystemExit) as error:
            tool.main(options)
        assert error.value.code == 2
    assert not output.exists()
