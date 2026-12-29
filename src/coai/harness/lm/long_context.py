"""Check causal scoring, chunked prefill and decoder state growth on local IDs.

Architecture and caching references for this independent CoAI evaluation:
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py
https://arxiv.org/abs/2302.13971
https://arxiv.org/abs/2505.09388
https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json

The default command uses tiny random weights for numerical and systems checks.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from ...cache_utils import DecoderCache
from ...models import AutoConfig, AutoModelForCausalLM
from ..backends.decoder import evaluation_mode
from ..vlm.multimodal_benchmark import _measure

__all__ = ["LongContextHarness", "benchmark_long_context", "main"]

_FAMILIES = ("cohere", "cohere2", "llama", "llama4_text", "mistral", "mixtral", "qwen2", "glm4",
              "qwen3", "qwen3_moe", "qwen3_5_text", "hrm_text", "gemma3_text")


def _lengths(values):
    lengths = tuple(values)
    if (not lengths or any(type(n) is not int or n < 1 for n in lengths)
            or any(a >= b for a, b in zip(lengths, lengths[1:]))):
        raise ValueError("Use strictly increasing positive context lengths")
    return lengths


def _nll(logits, targets):
    return F.cross_entropy(logits.float().flatten(0, 1), targets.reshape(-1), reduction="none")


def _finite(value):
    return value if math.isfinite(value) else None


class _Mismatch(Exception):
    """An invalid snapshot or tensor layout prevents further comparison."""


def _cache_bytes(cache: DecoderCache, batch, length):
    if (not isinstance(cache, DecoderCache) or cache.length != length
            or cache.batch_size != batch or not cache.layers):
        raise _Mismatch(f"Wrong cache metadata at length {length}")
    by_name = {}
    for layer in cache.layers:
        for name, tensor in layer.items():
            by_name[name] = by_name.get(name, 0) + tensor.numel() * tensor.element_size()
    total = sum(by_name.values())
    if total != cache.nbytes:
        raise _Mismatch(f"Inconsistent cache byte count at length {length}")
    kv = by_name.get("key", 0) + by_name.get("value", 0)
    return dict(kv_bytes=kv, state_bytes=total - kv, cache_bytes=total, bytes_by_name=by_name)


class LongContextHarness:
    """Compare dense, unpadded token rows on one CoAI causal LM in evaluation mode.

    The model must implement encode, output, decode and chunked prefill with
    DecoderCache snapshots. The caller retains the weights and training flags.
    """

    def __init__(self, model, *, chunk_size=64, warmup=1, repeats=3, atol=1e-5, rtol=1e-4):
        if any(type(n) is not int or n < 1 for n in (chunk_size, repeats)):
            raise ValueError("Use a positive integer chunk size and repeat count")
        if type(warmup) is not int or warmup < 0:
            raise ValueError("Use a nonnegative integer warmup count")
        if any(not 0 <= v < math.inf for v in (atol, rtol)):
            raise ValueError("Use finite nonnegative tolerances")
        self.model = model
        self.chunk_size = chunk_size
        self.warmup = warmup
        self.repeats = repeats
        self.atol = atol
        self.rtol = rtol

    def _error(self, actual, expected, name, failures):
        if (actual.shape != expected.shape or actual.dtype != expected.dtype
                or actual.device != expected.device):
            raise _Mismatch(f"Incompatible tensor for {name}")
        if not actual.numel():
            return 0.0
        # Promote half precision before subtraction and reject even matching infinities.
        if actual.element_size() < 4:
            actual, expected = actual.float(), expected.float()
        error = _finite((actual - expected).abs().amax().item())
        if error is None or not torch.allclose(actual, expected, atol=self.atol, rtol=self.rtol):
            failures.append(name)
        return error

    def _compare_cache(self, actual, expected, path, failures):
        if actual.owner is not expected.owner or len(actual.layers) != len(expected.layers):
            raise _Mismatch(f"Incompatible {path} cache owner or depth")
        errors = [0.0]
        for i, (left, right) in enumerate(zip(actual.layers, expected.layers, strict=True)):
            if left.keys() != right.keys():
                raise _Mismatch(f"Incompatible {path} cache fields at layer {i}")
            for key in left:
                errors.append(self._error(left[key], right[key], f"{path} layer {i} {key}", failures))
        return None if None in errors else max(errors)

    def _teacher(self, ids, hidden):
        # Keep vocabulary-sized projections local to each segment. The last
        # logit in a segment predicts the first token beyond its right edge.
        for start in range(0, ids.size(1) - 1, self.chunk_size):
            end = min(start + self.chunk_size, ids.size(1) - 1)
            logits = self.model.output(hidden[:, start:end])
            yield start, end, logits, _nll(logits, ids[:, start + 1:end + 1])

    def _verify(self, ids, row):
        model, failures = self.model, row["failures"]
        batch, length = len(ids), row["length"]
        prompt = ids[:, :length]
        # The final hidden state also gives an independent continuation oracle.
        hidden = model.encode(ids)
        cache = None
        total = cached_total = 0.0
        for start, end, expected, losses in self._teacher(ids, hidden):
            actual, cache = model.decode(prompt[:, start:end], cache)
            usage = _cache_bytes(cache, batch, end)
            label = f"segment [{start}, {end})"
            error = self._error(actual, expected, label + " logits", failures)
            observed = _nll(actual, ids[:, start + 1:end + 1])
            nll_error = self._error(observed, losses, label + " NLL", failures)
            total += losses.double().sum().item()
            cached_total += observed.double().sum().item()
            row["segments"].append(dict(
                start=start, end=end, targets=losses.numel(),
                mean_nll=_finite(losses.mean().item()), cached_mean_nll=_finite(observed.mean().item()),
                max_logit_error=error, max_nll_error=nll_error,
                boundary_error=_finite((actual[:, -1].float() - expected[:, -1].float()).abs().amax().item()),
                kv_bytes=usage["kv_bytes"], cache_bytes=usage["cache_bytes"],
            ))
        row.update(targets=batch * length, mean_nll=_finite(total / (batch * length)),
                   cached_mean_nll=_finite(cached_total / (batch * length)))
        for key in ("max_logit_error", "max_nll_error", "boundary_error"):
            values = [segment[key] for segment in row["segments"]]
            row[key] = None if None in values else max(values)
        last = expected[:, -1].clone()
        del expected, actual
        full_logits, full = model.prefill(prompt)
        _cache_bytes(full, batch, length)
        row["prefill_error"] = self._error(full_logits, last, "prefill logits", failures)
        row["decode_cache_error"] = self._compare_cache(cache, full, "decode", failures)
        del cache
        logits, chunked = model.prefill(prompt, chunk_size=self.chunk_size)
        row.update(_cache_bytes(chunked, batch, length))
        row["chunked_prefill_error"] = self._error(logits, last, "chunked prefill logits", failures)
        row["chunked_cache_error"] = self._compare_cache(chunked, full, "chunked prefill", failures)
        del full
        continued, extended = model.decode(ids[:, length:], chunked)
        _cache_bytes(extended, batch, length + 1)
        row["continuation_error"] = self._error(
            continued, model.output(hidden[:, length:]), "continuation logits", failures,
        )

    def _time(self, ids, row):
        def measure(fn):
            return _measure(fn, ids.device, self.warmup, self.repeats)

        model = self.model
        prompt, tail = ids[:, :-1], ids[:, -1:]

        def teacher_force():
            hidden = model.encode(prompt)
            return sum(loss.sum() for _, _, _, loss in self._teacher(ids, hidden))

        row["timings"] = dict(
            teacher_force=measure(teacher_force),
            prefill=measure(lambda: model.prefill(prompt)),
            chunked_prefill=measure(lambda: model.prefill(prompt, chunk_size=self.chunk_size)),
        )
        # Keep the reference and any unrelated snapshots out of timed trials.
        prefix = model.prefill(prompt, chunk_size=self.chunk_size)[1]
        row["timings"]["decode_one"] = measure(lambda: model.decode(tail, prefix))
        del prefix
        # Replay every trial from the same immutable prefix. Advance once
        # outside the clock, keeping only the current segment's history.
        cache = None
        for segment in row["segments"]:
            piece = prompt[:, segment["start"]:segment["end"]]
            segment["decode"] = measure(lambda: model.decode(piece, cache))
            cache = model.decode(piece, cache)[1]

    @torch.inference_mode()
    def run(self, tokens: Tensor, *, lengths=None) -> dict:
        """Evaluate prefix lengths L using L + 1 supplied IDs per row.

        Accept int32 or int64 [time] or [batch, time]. Each length starts
        from an empty cache. With no lengths, use every available target.
        """
        if (not isinstance(tokens, Tensor) or tokens.ndim not in (1, 2) or not tokens.numel()
                or tokens.dtype not in (torch.int32, torch.long) or tokens.size(-1) < 2):
            raise ValueError("Expected integer tokens [time] or [batch, time] with at least two IDs")
        lengths = _lengths((tokens.size(-1) - 1,) if lengths is None else lengths)
        width = lengths[-1] + 1
        config = self.model.config
        weight = self.model.embedding.weight
        device = weight.device
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Use a CPU or CUDA model")
        if width > tokens.size(-1) or width > config.max_position_embeddings:
            raise ValueError("Allow one continuation token beyond each prefix within the context limit")
        ids = tokens.reshape(-1, tokens.size(-1))[:, :width]
        if ids.min().item() < 0 or ids.max().item() >= config.vocab_size:
            raise ValueError("Token ID outside the model vocabulary")
        ids = ids.to(device=device, dtype=torch.long)
        rows = []
        with evaluation_mode(self.model):
            for length in lengths:
                sample = ids[:, :length + 1]
                row = dict(length=length, segments=[], failures=[], timings={})
                try:
                    self._verify(sample, row)
                except _Mismatch as exc:
                    row["failures"].append(str(exc))
                else:
                    if not row["failures"]:
                        self._time(sample, row)
                row["passed"] = not row["failures"]
                if rows and "kv_bytes" in row and "kv_bytes" in rows[-1]:
                    previous = rows[-1]
                    row["kv_growth_bytes_per_token"] = (
                        (row["kv_bytes"] - previous["kv_bytes"]) / (length - previous["length"])
                    )
                rows.append(row)
        return dict(
            family=config.model_type, weights_source="caller", tokens_source="caller",
            attention_backend=config.attention_backend, vocab_size=config.vocab_size,
            device=str(device), dtype=str(weight.dtype), torch=str(torch.__version__),
            hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            threads=torch.get_num_threads(), batch_size=len(ids), chunk_size=self.chunk_size,
            warmup=self.warmup, repeats=self.repeats, atol=self.atol, rtol=self.rtol,
            passed=all(row["passed"] for row in rows), results=rows,
        )


def benchmark_long_context(
    *, family="llama", tokens=None, lengths=None, chunk_size=64, device="cpu",
    warmup=1, repeats=3, seed=17, atol=1e-5, rtol=1e-4,
):
    """Build a tiny random CoAI decoder and test synthetic or supplied token IDs."""
    if family not in _FAMILIES:
        raise ValueError(f"Choose one of {_FAMILIES}")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("Use a positive integer chunk size")
    if lengths is None and tokens is None:
        lengths = [n for n in (chunk_size - 1, chunk_size, chunk_size + 1, 4 * chunk_size) if n > 0]
    if lengths is not None:
        lengths = _lengths(lengths)
    hybrid = {}
    if family == "llama4_text":
        hybrid = dict(attention_chunk_size=chunk_size, no_rope_layer_interval=2, floor_scale=chunk_size)
    if family == "mixtral":
        hybrid = dict(num_local_experts=4, sliding_window=None)
    if family == "glm4":
        hybrid = dict(partial_rotary_factor=0.5)
    if family == "cohere2":
        hybrid = dict(sliding_window=8, sliding_window_pattern=2)
    if family == "gemma3_text":
        hybrid = dict(sliding_window=32, sliding_window_pattern=2, query_pre_attn_scalar=8.,
                      compact_cache=True)
    if family == "qwen3_5_text":
        hybrid = dict(full_attention_interval=2, linear_num_key_heads=2, linear_num_value_heads=4,
                      linear_key_head_dim=8, linear_value_head_dim=8)
    config = AutoConfig.for_model(
        family, vocab_size=257, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=4 if family == "hrm_text" else 2,
        head_dim=8, max_position_embeddings=32768,
        attention_backend="sdpa", **hybrid,
    )
    if lengths and lengths[-1] >= config.max_position_embeddings:
        raise ValueError("The tiny decoder needs room for one continuation token")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = AutoModelForCausalLM.from_config(config).to(device).eval()
    synthetic = tokens is None
    if synthetic:
        tokens = torch.randint(config.vocab_size, (1, lengths[-1] + 1), generator=torch.Generator().manual_seed(seed))
    harness = LongContextHarness(model, chunk_size=chunk_size, warmup=warmup, repeats=repeats, atol=atol, rtol=rtol)
    report = harness.run(tokens, lengths=lengths)
    report.update(weights_source="tiny_random", tokens_source="synthetic" if synthetic else "caller", seed=seed)
    return report


def main(argv=None) -> int:
    """Run the offline demonstration and emit strict JSON, returning one on mismatch."""
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--family", choices=_FAMILIES, default="llama", help="Tiny random decoder")
    weights.add_argument("--checkpoint", type=Path, help="Local CoAI causal LM directory, requires --tokens")
    parser.add_argument("--tokens", type=Path, help="Local torch.save integer tensor, tiny models use IDs 0 to 256")
    parser.add_argument("--lengths", type=int, nargs="+", help="Increasing prompt lengths, plus one ID for continuation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--output", type=Path)
    options = vars(parser.parse_args(argv))
    path = options.pop("output")
    checkpoint = options.pop("checkpoint")
    source = options["tokens"]
    if checkpoint is not None and source is None:
        parser.error("--checkpoint requires --tokens")
    if source is not None:
        options["tokens"] = torch.load(source, map_location="cpu", weights_only=True)
        if not isinstance(options["tokens"], Tensor):
            parser.error("The local file must contain a single tensor")
    if checkpoint is None:
        report = benchmark_long_context(**options)
    else:
        if AutoConfig.from_pretrained(checkpoint).model_type not in _FAMILIES:
            parser.error(f"Expected a local text checkpoint from {_FAMILIES}")
        model = AutoModelForCausalLM.from_pretrained(checkpoint, device=options.pop("device"))
        options.pop("family")
        options.pop("seed")
        tokens = options.pop("tokens")
        lengths = options.pop("lengths")
        report = LongContextHarness(model, **options).run(tokens, lengths=lengths)
        report["weights_source"] = "local_checkpoint"
    if source is not None:
        report["tokens_source"] = "local_tensor"
    payload = json.dumps(report, indent=2, allow_nan=False)
    if path is not None:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload + "\n")
    print(payload)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
