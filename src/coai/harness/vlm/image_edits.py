"""Replay two Llama 4 sessions with edits, interruptions and changes in padding.

References
----------
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama4/modeling_llama4.py
https://docs.vllm.ai/en/latest/design/prefix_caching/
https://openai.com/index/meet-skydive/

The trace is synthetic and deterministic. A hook submits the replacement
while the previous call still owns the decoder. No sleeps, private service
APIs or assumptions about device scheduling are needed. Numerical auditing
uses a separate eager model and never contributes to the timed samples.
"""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from ...generation import MultimodalPrefixCache
from ...models import AutoConfig, AutoModelForImageTextToText, Llama4Processor
from ..skydive import SkydiveHarness
from ..stream.stream_adapters import LocalStreamAdapter


_POLICIES = ("private", "shared", "capped")
_LENGTH = 3
_BLOCK = 4


@dataclass(frozen=True)
class _Capture:
    pixels: torch.Tensor
    left: int = 0


class _Trace:
    """Same pixels in both namespaces, followed by one edited detail tile."""

    def __init__(self, config, device, seed):
        self.processor = Llama4Processor(config)
        self.device = device
        side = config.vision_config.image_size
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def frame():
            return torch.rand(3, side, 2 * side, generator=generator, device="cpu") * 2 - 1

        original = frame()
        changed = original.clone()
        changed[:, :, side:] *= -1
        self.frames = {
            "anchor": _Capture(original), "old": _Capture(original),
            "skipped": _Capture(frame()), "edit": _Capture(changed),
            "shift": _Capture(changed, 5), "restore": _Capture(changed),
            "burst1": _Capture(frame()), "burst2": _Capture(frame()),
            "replay": _Capture(original),
        }

    def pack(self, capture, suffix=()):
        prompt = self.processor([[[1, 3, 5], capture.pixels, [9, 11, *suffix]]], device=self.device)
        if capture.left:
            pad = (capture.left, 0)
            prompt["input_ids"] = F.pad(prompt["input_ids"], pad, value=self.processor.config.pad_token_id)
            prompt["attention_mask"] = F.pad(prompt["attention_mask"], pad, value=False)
        return prompt


class _Audit:
    """Validate every distribution and all visible KV, including discarded work."""

    def __init__(self, reference, trace):
        self.reference = reference
        self.trace = trace
        self.boundaries = 0
        self.planes = 0
        self.logit_error = self.kv_error = 0.0

    def check(self, tag, tokens, logits, cache):
        raw = self.trace.pack(self.trace.frames[tag], tokens)
        expected, full = self.reference.prefill(**raw)
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=3e-5)
        self.logit_error = max(self.logit_error, (logits - expected).abs().max().item())
        torch.testing.assert_close(cache.key_mask, full.key_mask)
        torch.testing.assert_close(cache.next_position, full.next_position)
        for actual, target in zip(cache.kv.layers, full.kv.layers, strict=True):
            for name in ("key", "value"):
                # The prefix store discards invisible padding and recreates
                # those planes as zeros. Only visible keys enter attention.
                a = actual[name].transpose(1, 2)[cache.key_mask]
                b = target[name].transpose(1, 2)[full.key_mask]
                torch.testing.assert_close(a, b, atol=1e-5, rtol=3e-5)
                self.kv_error = max(self.kv_error, (a - b).abs().max().item())
                self.planes += 1
        self.boundaries += 1
        expected[:, list(self.reference.config.media_ids)] = -torch.inf
        return int(expected.argmax(dim=-1).item())


class _Adapter(LocalStreamAdapter):
    """Capture work by response and preserve the actual scheduler's lifecycle."""

    def __init__(self, store, trace, namespace, audit):
        super().__init__(
            store.model, lambda snapshot: trace.pack(snapshot.frame.payload),
            max_new_tokens=_LENGTH, eos_token_ids=[], prefix_cache=store, namespace=namespace,
        )
        self.audit = audit
        self.requests = []

    def start(self, snapshot):
        encoded = []

        def count(module, args):
            encoded.append(len(args[0]))

        with self.model.vision_model.register_forward_pre_hook(count):
            state = super().start(snapshot)
        usage = state.prefix_usage
        tag = snapshot.frame.key
        self.requests.append({
            "frame": tag, "response": snapshot.response_id, "version": snapshot.version,
            "left_padding": snapshot.frame.payload.left, "prompt_tokens": usage.valid_tokens[0],
            "matched_tokens": state.matched_tokens, "projected_hits": state.projected_hits,
            "encoded_tiles": sum(encoded), "steps": 0, "visible": [],
        })
        if self.audit:
            self.expected = self.audit.check(tag, (), state.logits, state.cache)
        return state

    def step(self, state):
        row = self.requests[-1]
        if self.audit and state.pending is not None:
            # Observe the actual output projection without duplicating the
            # production step, which releases logits after choosing a token.
            captured = []

            def record(module, args, output):
                captured.append(output[:, -1])

            with self.model.lm_head.register_forward_hook(record):
                step = super().step(state)
            scores, = captured
            self.expected = self.audit.check(row["frame"], state.emitted[:-1], scores, state.cache)
        else:
            step = super().step(state)
        if self.audit and step.token_id != self.expected:
            raise AssertionError(f"Unexpected greedy token at {row['frame']}")
        row["steps"] += 1
        return step


def _store(model, kv, features, *, capped=False):
    return MultimodalPrefixCache(
        model, block_size=_BLOCK, max_bytes=kv, max_feature_bytes=features, coalesce_kv=True,
        max_namespace_bytes=kv // 2 if capped else None,
        max_namespace_feature_bytes=features // 2 if capped else None,
    )


def _capacity(model, trace):
    probe = _store(model, 1 << 25, 1 << 22)
    probe.prefill(trace.pack(trace.frames["anchor"]), namespace="A")
    info = probe.namespace_info("A")
    if (not info.kv_bytes or info.features != 3 or probe.info().evictions
            or probe.feature_info().evictions or probe.feature_info().bypasses):
        raise AssertionError("Cannot calibrate one full three-tile prompt")
    return info.kv_bytes, info.feature_bytes


def _deliver(session, tag, count):
    for _ in range(count):
        events = session.tick()
        tokens = [event for event in events if event.kind == "token"]
        if len(tokens) != 1 or not session.is_current(tokens[0]):
            raise AssertionError(f"Missing or stale output for {tag}")
        event = tokens[0]
        row = session.adapter.requests[-1]
        if (event.frame_key, event.version, event.response_id) != (tag, row["version"], row["response"]):
            raise AssertionError("Token delivered to the wrong response")
        row["visible"].append(event.token_id)
    if session.pending != (len(row["visible"]) < _LENGTH):
        raise AssertionError(f"Unexpected completion state for {tag}")


def _interrupt(session, trace, module, tag, replacements):
    """Inject changes during a real forward without a second inference thread."""
    def interrupt(module, args):
        for name in replacements:
            session.frame(name, trace.frames[name])

    with module.register_forward_pre_hook(interrupt):
        events = session.tick()
    if [(event.frame_key, event.kind) for event in events] != [(tag, "cancelled")]:
        raise AssertionError(f"Output escaped after superseding {tag}")


def _verify_session(session, names):
    rows = session.adapter.requests
    if [row["frame"] for row in rows] != names:
        raise AssertionError("The processor saw a dropped or reordered frame")
    received = [(row["frame"], token) for row in rows for token in row["visible"]]
    history = [(e.frame_key, e.token_id) for e in session.history if e.kind == "token"]
    if received != history or session.metrics.tokens != len(received):
        raise AssertionError("Delivered tokens differ from session history")
    return rows


def _run(model, trace, capacity, policy, audit=None):
    kv, features = capacity
    if policy == "private":
        stores = {name: _store(model, kv, features) for name in ("A", "B")}
    else:
        shared = _store(model, 2 * kv, 2 * features, capped=policy == "capped")
        stores = {"A": shared, "B": shared}

    def session(name):
        return SkydiveHarness(_Adapter(stores[name], trace, name, audit), clock_ms=lambda: 0)

    with session("A") as quiet, session("B") as busy:
        quiet.frame("anchor", trace.frames["anchor"])
        quiet.text("describe")
        _deliver(quiet, "anchor", 1)
        busy.frame("old", trace.frames["old"])
        busy.text("describe")
        _interrupt(busy, trace, model.vision_model, "old", ("skipped", "edit"))
        _deliver(busy, "edit", _LENGTH)
        busy.frame("shift", trace.frames["shift"])
        _deliver(busy, "shift", 1)
        _interrupt(busy, trace, model.lm_head, "shift", ("restore",))
        _deliver(busy, "restore", _LENGTH)
        for tag in ("burst1", "burst2"):
            busy.frame(tag, trace.frames[tag])
            _deliver(busy, tag, _LENGTH)

        # Keep A's private response alive until B has filled both tiers.
        # Inspect the stores before A touches the eviction order again.
        before = {name: asdict(store.namespace_info(name)) for name, store in stores.items()}
        for field, limit in (("kv_bytes", kv), ("feature_bytes", features)):
            charges = [item[field] for item in before.values()]
            if sum(charges) > 2 * limit or policy != "shared" and max(charges) > limit:
                raise AssertionError(f"Exceeded the {field} limit under {policy}")
        _deliver(quiet, "anchor", _LENGTH - 1)
        quiet.frame("replay", trace.frames["replay"])
        _deliver(quiet, "replay", _LENGTH)
        a = _verify_session(quiet, ["anchor", "replay"])
        b = _verify_session(busy, ["old", "edit", "shift", "restore", "burst1", "burst2"])
        stats = busy.metrics

    old, edit, moved = b[:3]
    if (old["matched_tokens"] or old["projected_hits"] or old["visible"]
            or old["encoded_tiles"] != 3 or old["steps"]):
        raise AssertionError("Expected a cold, superseded request in B")
    if not 0 < edit["matched_tokens"] < edit["prompt_tokens"] or edit["encoded_tiles"] != 2:
        raise AssertionError("Only the changed tile and the overview should run through vision")
    if (moved["matched_tokens"] or moved["projected_hits"] != 3
            or moved["encoded_tiles"] or moved["steps"] != 2):
        raise AssertionError("Padding changes must invalidate decoder keys independently of projections")
    if (stats.interruptions, stats.stale_prefills, stats.stale_steps, stats.coalesced_frames) != (2, 1, 1, 1):
        raise AssertionError("Expected a cancelled prefill, cancelled step and one dropped frame")
    if policy != "shared" and a[-1]["matched_tokens"] != a[-1]["prompt_tokens"]:
        raise AssertionError("A full private allocation must retain the quiet prompt")
    return {
        "sessions": {"A": a, "B": b}, "before_replay": before,
        "stale_prefills": stats.stale_prefills, "stale_steps": stats.stale_steps,
        "coalesced_frames": stats.coalesced_frames,
        "visible_tokens": sum(len(r["visible"]) for r in a + b),
        "encoded_tiles": sum(r["encoded_tiles"] for r in a + b),
        "replay_tokens": a[-1]["matched_tokens"],
    }


def _sample(model, trace, capacity, policy, verified):
    """Include processing, KV lookup, cancelled work, decoding and session teardown."""
    device = trace.device
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    result = _run(model, trace, capacity, policy)
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = (perf_counter() - start) * 1000
    peak = torch.cuda.max_memory_allocated(device) - baseline if cuda else None
    if result != verified:
        raise AssertionError(f"Timed run diverged from audited trace for {policy}")
    return {"trace_ms": elapsed, "peak_increment_bytes": peak}


@torch.inference_mode(False)
@torch.no_grad()
def benchmark_image_edits(*, device="cpu", expert_backend="eager", repeats=3, seed=713):
    """Run a correctness-gated, paired Llama 4 two-session replay.

    Returns a JSON-compatible dictionary of logical residency, visible
    tokens, numerical errors and synchronized end-to-end trace samples.
    CUDA measurements reset process-wide peak counters on the selected
    device. Run on an idle device in a dedicated benchmarking process.
    """
    if type(repeats) is not int or repeats < 1 or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Use positive integer repeats and an integer seed in [0, 2**63)")
    target = torch.device(device)
    if target.type not in ("cpu", "cuda") or expert_backend not in ("eager", "cuda"):
        raise ValueError("Choose CPU or CUDA and an eager or cuda expert backend")
    if expert_backend == "cuda" and (target.type != "cuda" or torch.version.hip):
        raise ValueError("CUDA expert decoding requires an NVIDIA device")
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        base = AutoConfig.for_model("llama4")
        # Move the NoPE temperature boundary into the short prompt. Keep
        # the same geometry and parameter names for both model instances.
        text = replace(base.text_config, floor_scale=4, num_local_experts=16)
        config = replace(base, text_config=text)
        candidate = replace(base, text_config=replace(text, expert_backend=expert_backend))
        reference = AutoModelForImageTextToText.from_config(config).float().eval()
        model = AutoModelForImageTextToText.from_config(candidate).float().eval()
        model.load_state_dict(reference.state_dict(), strict=True)
    model.to(target)
    reference.to(target)
    device = model.embedding.weight.device
    trace = _Trace(config, device, seed)
    capacity = _capacity(model, trace)
    reports = {}
    for policy in _POLICIES:
        audit = _Audit(reference, trace)
        result = _run(model, trace, capacity, policy, audit)
        if reports:
            for name, rows in result["sessions"].items():
                expected = reports["private"]["trace"]["sessions"][name]
                if [r["visible"] for r in rows] != [r["visible"] for r in expected]:
                    raise AssertionError("Changing the retention policy changed the response")
        reports[policy] = {
            "trace": result,
            "audit": {"boundaries": audit.boundaries, "kv_planes": audit.planes,
                      "max_logit_error": audit.logit_error, "max_kv_error": audit.kv_error},
            "samples": [],
        }
    # All policies have warmed up on an audited run. Rotate the first
    # timed policy across rounds and start every run with empty stores.
    del audit, reference
    for iteration in range(repeats):
        offset = iteration % len(_POLICIES)
        for policy in _POLICIES[offset:] + _POLICIES[:offset]:
            report = reports[policy]
            report["samples"].append(_sample(model, trace, capacity, policy, report["trace"]))
    for report in reports.values():
        report["median_ms"] = median(s["trace_ms"] for s in report["samples"])
    return {
        "schema": "coai.image_edits.v1", "family": "llama4", "weights": "tiny random float32",
        "device": str(device), "torch": str(torch.__version__), "threads": torch.get_num_threads(),
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "expert_backend": expert_backend, "experts": text.num_local_experts,
        "floor_scale": text.floor_scale, "seed": seed, "repeats": repeats,
        "block_size": _BLOCK, "response_limit": _LENGTH,
        "total_kv_bytes": 2 * capacity[0], "total_feature_bytes": 2 * capacity[1],
        "policies": reports,
    }


def main(argv=None):
    """Write strict JSON without replacing an existing report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--expert-backend", choices=("eager", "cuda"), default="eager")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    if path and path.exists():
        parser.error("Choose a new output file")
    # Large host thread pools overwhelm this intentionally small model.
    # Restore the caller's setting when invoking the CLI in-process.
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        report = benchmark_image_edits(**options)
    except ValueError as exc:
        parser.error(str(exc))
    finally:
        torch.set_num_threads(threads)
    encoded = json.dumps(report, allow_nan=False, indent=2)
    if path:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(encoded + "\n")
    print(encoded)
    return 0
