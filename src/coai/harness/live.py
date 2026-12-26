"""Paired, local full-duplex vision-to-text replay across CoAI families.

Observable interruption behavior
https://openai.com/index/meet-skydive/

A scheduler-only simulation answers how much queued work can be dropped.
Here a real local transformer executes every retained prefill and decoding
step. Input order is fixed. This is a controlled trace, not a measurement
of camera frame rate or speech recognition.
"""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from ..generation import MultimodalPrefixCache
from ..models import (
    AutoConfig, AutoModelForImageTextToText, Gemma3Processor, Idefics3Processor,
    InternVLProcessor, LlavaProcessor, LlavaNextProcessor, LoopVLProcessor, Mistral3Processor,
    Ministral3Processor, MllamaProcessor,
    PaliGemmaProcessor, SmolVLMProcessor,
)
from .skydive import SkydiveHarness
from .stream_adapters import LocalStreamAdapter


_PROCESSORS = {
    "smolvlm": SmolVLMProcessor, "internvl": InternVLProcessor, "mistral3": Mistral3Processor,
    "ministral3_vl": Ministral3Processor,
    "llava": LlavaProcessor,
    "llava_next": LlavaNextProcessor,
    "idefics3": Idefics3Processor, "gemma3": Gemma3Processor, "paligemma": PaliGemmaProcessor,
    "mllama": MllamaProcessor, "loopvl": LoopVLProcessor,
}


@dataclass(frozen=True)
class LiveTrace:
    """Counters for one sequence of changed pixels and transcript revisions."""

    starts: int
    steps: int
    interruptions: int
    coalesced_frames: int
    duplicate_frames: int
    prompt_tokens: int
    matched_tokens: int
    projected_hits: int
    resident_bytes: int
    output: tuple[tuple[int, ...], ...]
    frame_keys: tuple[str, ...]


@dataclass(frozen=True)
class LiveResult:
    family: str
    device: str
    torch_version: str
    dtype: str
    seed: int
    direct: LiveTrace
    reuse: LiveTrace | None
    direct_ms: tuple[float, ...]
    reuse_ms: tuple[float, ...]
    matches: int
    compared: int
    median_speedup: float | None


class _RecordedAdapter(LocalStreamAdapter):
    """Keep counters only. No frame tensors or generated caches enter reports."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompts = []
        self.outputs = []

    def start(self, snapshot):
        state = super().start(snapshot)
        self.prompts.append((snapshot.frame.key, state.prompt_tokens, state.matched_tokens, state.projected_hits))
        return state

    def close(self, state):
        self.outputs.append(tuple(state.emitted))
        super().close(state)


def _one_run(model, processor, frames, new_tokens, budget, features):
    device = model.embedding.weight.device
    family = model.config.model_type

    def pack(snapshot):
        # These are synthetic, ordinary text IDs. External tokenization is
        # independent of the timing comparison and never uses model output.
        ids = [21, 22, 23, 24] + [32 + ord(c) % 23 for c in snapshot.text]
        image = snapshot.frame.payload
        if family == "paligemma":
            return processor([ids], [image], device=device)
        if family in ("gemma3", "loopvl"):
            return processor([ids], images=[[image]], device=device)
        return processor([[image, ids]], device=device)

    cache = None
    if budget:
        cache = MultimodalPrefixCache(model, max_bytes=budget, block_size=4, max_feature_bytes=features)
    policy = _RecordedAdapter(
        model, pack, max_new_tokens=new_tokens, eos_token_ids=[],
        prefix_cache=cache, namespace="one-session" if budget else None,
    )
    visible = []
    with SkydiveHarness(policy) as session:
        def advance():
            for event in session.tick():
                if event.kind == "token":
                    if not session.is_current(event):
                        raise AssertionError("Published a token after its input changed")
                    visible.append(event.token_id)

        def finish():
            for _ in range(new_tokens + 2):
                if not session.pending:
                    return
                advance()
            raise AssertionError("Stream did not reach a terminal event")

        session.frame("A", frames[0])
        session.asr("show", segment_id="a", at_ms=session.now_ms(), final=False)
        advance()
        session.asr("show item", segment_id="a", at_ms=session.now_ms())
        advance()
        session.frame("B", frames[1])
        session.frame("C", frames[2])
        session.frame("C", frames[2])
        finish()
        session.text("describe")
        finish()
        session.frame("A", frames[0])
        finish()
        # Return to the same pixels and final transcript. PrefixLM models
        # can restore this complete bidirectional boundary without slicing.
        session.frame("C", frames[2])
        finish()
        metrics = session.metrics
        if tuple(visible) != tuple(token for row in policy.outputs for token in row):
            raise AssertionError("Visible token stream differs from committed decoding work")
        keys = tuple(row[0] for row in policy.prompts)
        if keys != ("A", "A", "C", "C", "A", "C") or metrics.interruptions != 2:
            raise AssertionError(f"Unexpected scheduling trace {keys}")

    return LiveTrace(
        metrics.starts, metrics.steps, metrics.interruptions, metrics.coalesced_frames,
        metrics.duplicate_frames, sum(p[1] for p in policy.prompts),
        sum(p[2] for p in policy.prompts), sum(p[3] for p in policy.prompts),
        cache.info().tensor_bytes + cache.feature_info().tensor_bytes if cache else 0,
        tuple(policy.outputs), keys,
    )


def benchmark_live(
    family: str, *, device="cpu", seed=71, repeats=3, new_tokens=4,
    cache_bytes=4 << 20, feature_bytes=1 << 20, require_match=True,
) -> LiveResult:
    """Measure paired runs with fresh stores and identical inputs on a tiny model.

    All families use a common 16x16 synthetic frame. Each processor applies
    its own patch geometry and image delimiters. Mllama keeps cross-attention
    memory in a separate model-specific structure and runs the direct trace.
    """
    if family not in _PROCESSORS:
        raise ValueError("Unknown live model family")
    if (type(repeats) is not int or repeats < 1 or type(new_tokens) is not int or new_tokens < 2
            or type(cache_bytes) is not int or cache_bytes <= 0 or type(feature_bytes) is not int
            or feature_bytes < 0):
        raise ValueError("Expected positive repeats, at least two tokens and valid byte budgets")
    device = torch.device(device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        config = AutoConfig.for_model(family)
        model = AutoModelForImageTextToText.from_config(config).eval().to(device)
        frames = torch.rand(3, 3, 16, 16).to(device)
    processor = _PROCESSORS[family](config)
    reusable = callable(getattr(model, "plan_prefix", None))
    if not callable(getattr(model, "cached_suffix", None)):
        feature_bytes = 0
    budgets = (0, cache_bytes) if reusable else (0,)
    measurements = {n: [] for n in budgets}
    records = {}

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for iteration in range(repeats + 1):
        order = budgets if iteration % 2 else budgets[::-1]
        for budget in order:
            sync()
            start = perf_counter()
            trace = _one_run(model, processor, frames, new_tokens, budget, feature_bytes)
            sync()
            duration = 1000 * (perf_counter() - start)
            if iteration:
                measurements[budget].append(duration)
                if records[budget] != trace:
                    raise AssertionError("Repeated workload changed its output or counters")
            records[budget] = trace

    direct, reuse = records[0], records.get(cache_bytes)
    matches = compared = 0
    speedup = None
    if reuse:
        if reuse.frame_keys != direct.frame_keys or reuse.steps != direct.steps:
            raise AssertionError("Different arrival or decoding schedules")
        for a, b in zip(direct.output, reuse.output, strict=True):
            for left, right in zip(a, b, strict=True):
                matches += int(left == right)
                compared += 1
        if require_match and matches != compared:
            raise AssertionError(f"Greedy sequence mismatch on {family}: {matches}/{compared}")
        speedup = median(measurements[0]) / median(measurements[cache_bytes])
    return LiveResult(
        family, torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        str(torch.__version__), str(model.embedding.weight.dtype), seed,
        direct, reuse, tuple(measurements[0]), tuple(measurements.get(cache_bytes, ())),
        matches, compared, speedup if matches == compared else None,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=sorted(_PROCESSORS), action="append")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.device == "cpu":
        torch.set_num_threads(1)
    reports = [
        asdict(benchmark_live(key, device=args.device, repeats=args.repeats,
                              new_tokens=args.tokens, seed=args.seed))
        for key in args.family or sorted(_PROCESSORS)
    ]
    content = json.dumps(reports, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(content + "\n", encoding="utf-8")
    else:
        print(content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
