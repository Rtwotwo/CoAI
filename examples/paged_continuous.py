"""Compare independent visual requests on packed and paged KV storage."""

import argparse
import math

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def run(model, backend, prompt):
    engine = ContinuousBatcher(
        model, ContinuousLimits(2 << 20, max_active=2, resident_bytes=1 << 20),
        decode_backend=backend, page_size=8,
    )

    def enqueue(name, row):
        engine.submit(name, row, namespace="album", max_new_tokens=6, stop_token_ids=())

    enqueue("question", prompt)
    enqueue("interrupt", [[31] * 16])
    events = list(engine.step())
    if not engine.cancel("interrupt"):
        raise RuntimeError("Expected an active request")
    enqueue("replay", prompt)
    while not engine.idle:
        events.extend(engine.step())
    if any(t.request_id == "interrupt" and t.index for t in events):
        raise RuntimeError("A cancelled request emitted a stale token")
    replay = next(t for t in events if t.request_id == "replay")
    if replay.matched_tokens != replay.prompt_tokens:
        raise RuntimeError("Expected a complete prefix hit")
    engine.clear_namespace("album")
    print(backend, "pool bytes", engine.pool_bytes, "active bytes", engine.info().active_kv_bytes)
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(314)
    config = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(config).eval().to(args.device)
    prompt = [torch.rand(3, 16, 32), [33, 34, 35]]
    expected = run(model, "packed", prompt)
    actual = run(model, "paged_cuda" if model.embedding.weight.is_cuda else "paged", prompt)
    for a, b in zip(actual, expected, strict=True):
        if ((a.request_id, a.index, a.token_id) != (b.request_id, b.index, b.token_id)
                or not math.isclose(a.logprob, b.logprob, rel_tol=3e-5, abs_tol=3e-5)):
            raise RuntimeError("Page replay differs from packed decode")
    print("Verified", len(actual), "events including interruption and replay")


if __name__ == "__main__":
    main()
