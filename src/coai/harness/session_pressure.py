"""Measure eviction and visible tokens in two local Skydive video sessions.

Scheduling and prefix reuse
https://openai.com/index/meet-skydive/
https://arxiv.org/abs/2312.07104
https://docs.vllm.ai/en/latest/design/prefix_caching/

Video layouts
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen3_vl/processing_qwen3_vl.py
https://huggingface.co/Qwen/Qwen3.5-0.8B
https://huggingface.co/Qwen/Qwen3.5-35B-A3B
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from threading import Event

import torch

from ..generation import MultimodalPrefixCache
from ..models import (
    AutoConfig, AutoModelForImageTextToText, LlavaNextVideoProcessor,
    Qwen3VLProcessor, Qwen3_5MoeProcessor, Qwen3_5Processor,
)
from ..models.vision_language.qwen3_vl import Video
from .skydive import SkydiveHarness
from .stream_adapters import LocalStreamAdapter


_PROCESSORS = {
    "llava_next_video": LlavaNextVideoProcessor,
    "qwen3_vl": Qwen3VLProcessor,
    "qwen3_5": Qwen3_5Processor,
    "qwen3_5_moe": Qwen3_5MoeProcessor,
}
_BLOCK_SIZE = 4
_ANSWER = 4
_TIMES = (10, 11, 12, 13)


class _Trace:
    """Use equal token layouts across namespaces, including the time labels."""

    def __init__(self, model, seed):
        config = model.config
        self.process = _PROCESSORS[config.model_type](config)
        self.device = model.embedding.weight.device
        self.pooled = config.model_type == "llava_next_video"
        self.tower = model.model.vision_tower if self.pooled else model.model.visual
        vision = config.vision_config
        side = vision.image_size if self.pooled else 2 * vision.spatial_merge_size * vision.patch_size
        channels = vision.num_channels if self.pooled else vision.in_channels
        stride = 2 if self.pooled else vision.temporal_patch_size
        generator = torch.Generator().manual_seed(seed)

        def clip():
            return torch.randn(len(_TIMES) * stride, channels, side, side, generator=generator)

        anchor, old = clip(), clip()
        # Even the identical first pair must be encoded in B's namespace.
        old[:stride] = anchor[:stride]
        latest = old.clone()
        latest[-1].neg_()
        self.clips = {
            "anchor": (anchor, _TIMES), "old": (old, _TIMES), "pending": (clip(), _TIMES),
            "latest": (latest, _TIMES), "retime": (latest, (10, 11, 12, 14)),
            "burst-1": (clip(), _TIMES), "burst-2": (clip(), _TIMES),
            "burst-3": (clip(), _TIMES), "replay": (anchor, _TIMES),
        }

    def prompt(self, capture, answer=()):
        frames, timestamps = capture
        if self.pooled:
            parts = [[1, 2, *timestamps], frames]
        else:
            parts = [[1, 2], Video(frames, [[t] for t in timestamps])]
        return self.process([[*parts, [21, 22, *answer]]], device=self.device)


class _MeasuredAdapter(LocalStreamAdapter):
    """Keep the stale prefill in the work ledger, even when it yields no tokens."""

    def __init__(self, store, trace, namespace):
        super().__init__(
            store.model, lambda snapshot: trace.prompt(snapshot.frame.payload),
            max_new_tokens=_ANSWER, eos_token_ids=[], prefix_cache=store, namespace=namespace,
        )
        self.trace = trace
        self.requests = []

    def start(self, snapshot):
        groups = []

        def observe(module, args):
            groups.append(len(args[0]) if self.trace.pooled else int(args[1][:, 0].sum()))

        with self.trace.tower.register_forward_pre_hook(observe):
            state = super().start(snapshot)
        usage = state.prefix_usage
        self.requests.append({
            "tag": snapshot.frame.key, "response_id": snapshot.response_id, "version": snapshot.version,
            "frame_at_ms": snapshot.frame.at_ms, "timestamp_ids": list(snapshot.frame.payload[1]),
            "prompt_tokens": usage.valid_tokens[0], "matched_tokens": usage.matched_tokens[0],
            "computed_tokens": usage.computed_tokens, "matched_groups": usage.matched_video_groups[0],
            "projection_hits": usage.projected_hits, "projection_misses": usage.projected_misses,
            "vision_calls": len(groups), "encoded_groups": sum(groups), "decode_tokens": 0,
            "token_ids": [],
        })
        return state

    def step(self, state):
        decoding = state.pending is not None
        result = super().step(state)
        self.requests[-1]["decode_tokens"] += int(decoding)
        return result


def _read(session, tag, count=_ANSWER):
    """Check each token at delivery against an uncached, teacher-forced forward."""
    adapter = session.adapter
    model = adapter.model
    for _ in range(count):
        events = session.tick()
        tokens = [event for event in events if event.kind == "token"]
        if len(tokens) != 1 or not session.is_current(tokens[0]) or tokens[0].frame_key != tag:
            raise AssertionError(f"Expected one current token for {tag}, got {events}")
        event = tokens[0]
        row = adapter.requests[-1]
        if (row["tag"], row["version"], row["response_id"], row["frame_at_ms"]) != (
            tag, event.version, event.response_id, event.frame_at_ms,
        ):
            raise AssertionError(f"Token from the wrong response for {tag}")
        ids = row["token_ids"]
        prompt = adapter.trace.prompt(adapter.trace.clips[tag], ids)
        logits, _ = model.prefill(**prompt)
        logits[:, list(model.config.media_ids)] = -torch.inf
        expected = int(logits.argmax())
        if event.token_id != expected:
            raise AssertionError(f"{tag} token {len(ids)} was {event.token_id}, expected {expected}")
        ids.append(event.token_id)
    if session.pending != (len(ids) < _ANSWER):
        raise AssertionError(f"Unexpected response length for {tag}")


def _interrupt(session, trace):
    """Hold B inside its first real tower call until both replacements arrive."""
    entered, release = Event(), Event()

    def pause(module, args):
        entered.set()
        if not release.wait(30):
            raise TimeoutError("Video replacement stalled inside the tower")

    session.frame("old", trace.clips["old"])
    session.text("caption")
    with ThreadPoolExecutor(max_workers=1) as worker, trace.tower.register_forward_pre_hook(pause):
        first = worker.submit(session.tick)
        # Surface worker errors immediately if the prompt fails before the hook.
        first.add_done_callback(lambda _: entered.set())
        try:
            if not entered.wait(20):
                raise TimeoutError("The old clip did not enter the tower")
            if first.done():
                first.result()
                raise AssertionError("The old clip bypassed the vision barrier")
            session.frame("pending", trace.clips["pending"])
            session.frame("latest", trace.clips["latest"])
        finally:
            release.set()
        events = first.result()
    if [(event.kind, event.frame_key) for event in events] != [("cancelled", "old")]:
        raise AssertionError(f"Unexpected output from the interrupted prefill: {events}")
    metrics = session.metrics
    if (metrics.interruptions, metrics.stale_prefills, metrics.coalesced_frames) != (1, 1, 1):
        raise AssertionError("Expected one stale prefill and one coalesced replacement")
    _read(session, "latest")


def _residency(store, namespace):
    info = store.namespace_info(namespace)
    return {**asdict(info), "tensor_bytes": info.tensor_bytes}


def _calibrate(model, trace):
    """Size both global budgets from a complete cold prompt in a disposable store."""
    probe = MultimodalPrefixCache(
        model, block_size=_BLOCK_SIZE, video_granularity="group",
        max_bytes=1 << 26, max_feature_bytes=1 << 24,
    )
    probe.prefill(trace.prompt(trace.clips["anchor"]), namespace="A")
    single = _residency(probe, "A")
    features = probe.feature_info()
    if (probe.info().evictions or features.evictions or features.bypasses
            or not single["kv_bytes"] or not single["feature_bytes"]):
        raise AssertionError("Calibration failed to retain one complete prompt")
    return single


def _summary(session, tags):
    """Audit committed history too, including any token omitted from delivery."""
    requests = session.adapter.requests
    if [row["tag"] for row in requests] != tags:
        raise AssertionError("Unexpected prefill order")
    delivered = [(row["tag"], token) for row in requests for token in row["token_ids"]]
    history = [(e.frame_key, e.token_id) for e in session.history if e.kind == "token"]
    metrics = session.metrics
    if delivered != history or metrics.tokens != len(delivered):
        raise AssertionError("Mismatch between verified tokens and committed history")
    return {
        "requests": requests, "verified_tokens": len(delivered),
        "interruptions": metrics.interruptions, "stale_prefills": metrics.stale_prefills,
        "coalesced_frames": metrics.coalesced_frames,
    }


def _run(model, trace, single, *, capped):
    budgets = {
        "max_bytes": 2 * single["kv_bytes"],
        "max_feature_bytes": 2 * single["feature_bytes"],
        "max_namespace_bytes": single["kv_bytes"] if capped else None,
        "max_namespace_feature_bytes": single["feature_bytes"] if capped else None,
    }
    store = MultimodalPrefixCache(model, block_size=_BLOCK_SIZE, video_granularity="group", **budgets)

    def session(namespace):
        # All captures share a synthetic clock tick. Only the barrier orders the edit.
        return SkydiveHarness(_MeasuredAdapter(store, trace, namespace), clock_ms=lambda: 0)

    burst = ["retime", "burst-1", "burst-2", "burst-3"]
    with session("A") as quiet, session("B") as noisy:
        quiet.frame("anchor", trace.clips["anchor"])
        quiet.text("caption")
        _read(quiet, "anchor", 1)
        if _residency(store, "A") != single:
            raise AssertionError("A did not start with a full prompt")

        _interrupt(noisy, trace)
        for tag in burst:
            noisy.frame(tag, trace.clips[tag])
            _read(noisy, tag)

        # Measure before A touches the LRU again. A's live response owns a
        # private snapshot and can finish even when the shared path is gone.
        before = {name: _residency(store, name) for name in ("A", "B")}
        evictions = {"kv": store.info().evictions, "features": store.feature_info().evictions}
        if not all(evictions.values()):
            raise AssertionError("The burst must cause evictions in both stores")
        _read(quiet, "anchor", _ANSWER - 1)
        quiet.frame("replay", trace.clips["replay"])
        _read(quiet, "replay")
        a = _summary(quiet, ["anchor", "replay"])
        b = _summary(noisy, ["old", "latest", *burst])

    first = b["requests"][0]
    if first["matched_tokens"] or first["projection_hits"] or first["token_ids"]:
        raise AssertionError("B's stale request must start cold and publish no tokens")
    replay = a["requests"][-1]
    if capped and (before["A"] != single or replay["computed_tokens"]):
        raise AssertionError("A lost its prompt under the two-session ceilings")
    requests = a["requests"] + b["requests"]
    totals = {key: sum(row[key] for row in requests) for key in (
        "vision_calls", "encoded_groups", "computed_tokens", "decode_tokens",
    )}
    totals["verified_tokens"] = a["verified_tokens"] + b["verified_tokens"]
    return {
        "budgets": budgets, "before_replay": before, "burst_evictions": evictions,
        "retained_tokens": replay["matched_tokens"], "prompt_tokens": replay["prompt_tokens"],
        "totals": totals, "kv": asdict(store.info()), "features": asdict(store.feature_info()),
        "sessions": {"A": a, "B": b},
    }


@torch.inference_mode(False)
@torch.no_grad()
def compare_session_pressure(family="qwen3_vl", *, device="cpu", seed=551, tag="session-pressure"):
    """Replay one deterministic schedule with identical weights, media and global budgets."""
    if family not in _PROCESSORS:
        raise ValueError(f"Expected a video family from {tuple(_PROCESSORS)}")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        config = AutoConfig.for_model(family)
        model = AutoModelForImageTextToText.from_config(config).float().eval()
    model.to(device)
    trace = _Trace(model, seed)
    single = _calibrate(model, trace)
    target = trace.device
    return {
        "schema": "coai.session_pressure.v1", "tag": tag, "family": family,
        "device": str(target), "torch": str(torch.__version__), "seed": seed,
        "hardware": torch.cuda.get_device_name(target) if target.type == "cuda" else "cpu",
        "weights": "tiny random float32", "block_size": _BLOCK_SIZE, "video_granularity": "group",
        "group_unit": "frame" if trace.pooled else "temporal patch",
        "single_prompt": single,
        "policies": {
            "lru": _run(model, trace, single, capped=False),
            "namespace": _run(model, trace, single, capped=True),
        },
    }


def main(argv=None):
    """Write a strict JSON report to stdout and optionally to a UTF-8 file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--family", choices=tuple(_PROCESSORS), default="qwen3_vl")
    parser.add_argument("--seed", type=int, default=551)
    parser.add_argument("--tag", default="session-pressure")
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    encoded = json.dumps(compare_session_pressure(**options), allow_nan=False, indent=2)
    if path is not None:
        path.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
