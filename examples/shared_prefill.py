"""Batch three images, borrow one prompt twice and verify the serial baseline."""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def replay(model, rows, batched):
    engine = ContinuousBatcher(
        model, ContinuousLimits(4 << 20, max_active=4, max_prefill_tokens=512),
        decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        page_size=16, share_prefix_pages=True, batch_shared_prefill=batched,
    )

    def submit(name, row):
        engine.submit(name, row, namespace="album", max_new_tokens=5, stop_token_ids=())

    for i, row in enumerate(rows):
        submit(str(i), row)
    submit("copy", rows[0])
    events = list(engine.step())
    first = engine.page_info()
    print("batched", batched, "cold calls", first.cold_forwards,
          "padding", first.padding_columns, "borrowed pages", first.borrowed_pages)
    if first.full_hits != 1 or first.cold_forwards != (1 if batched else len(rows)):
        raise RuntimeError("Unexpected cold prefill schedule")
    if not engine.cancel("0"):
        raise RuntimeError("Expected the original reader to be active")
    submit("late", rows[0])
    while not engine.idle:
        events.extend(engine.step())
    if engine.page_info().full_hits != 2 or engine.info().active_kv_bytes:
        raise RuntimeError("Expected two exact hits and all readers to retire")
    return [(e.request_id, e.index, e.token_id) for e in events], torch.tensor([e.logprob for e in events])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(314)
    model = AutoModelForImageTextToText.from_config(AutoConfig.for_model("llama4")).to(args.device).eval()
    rows = [[torch.rand(3, 16, width), [38 + i] * (25 + i * 9)]
            for i, width in enumerate((32, 16, 16))]
    expected, scores = replay(model, rows, False)
    actual, observed = replay(model, rows, True)
    if expected != actual:
        raise RuntimeError("Batched generation changed a token or delivery order")
    torch.testing.assert_close(observed, scores, rtol=0, atol=3e-5)
    print("Verified", len(actual), "tokens including cancellation and late reuse")


if __name__ == "__main__":
    main()
