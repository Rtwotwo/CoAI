"""Answer four edits in one decoder call and compare with serial page reads."""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def replay(model, image, second, packed):
    engine = ContinuousBatcher(
        model, ContinuousLimits(4 << 20, max_active=6),
        decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        page_size=7, share_prefix_pages=True, direct_suffix=True, batch_suffix=packed,
    )
    question = [44] * 65

    def submit(name, tail, *rest):
        engine.submit(name, [image, question + tail, *rest], namespace="album",
                      max_new_tokens=5, stop_token_ids=())

    submit("parent", [50])
    events = list(engine.step())
    submit("one", [51])
    submit("long", [52] * 21)
    submit("photo", [53], second, [46] * 9)
    submit("last", [54] * 6)
    submit("copy", [51])
    first = engine.step()
    events.extend(first)
    stats = engine.page_info()
    print("strategy", engine.last_step.prefill_strategy, "new positions", engine.last_step.prefill_tokens,
          "packed rows", stats.suffix_rows, "exact hits", stats.full_hits)
    if (stats.direct_hits != 4 or stats.full_hits != 1 or stats.suffix_rows != 4 * int(packed)
            or stats.restored_columns or stats.padding_columns):
        raise RuntimeError("Expected four edits and one duplicate")
    if not engine.cancel("parent"):
        raise RuntimeError("Expected one live parent")
    while not engine.idle:
        events.extend(engine.step())
    if engine.info().active_kv_bytes:
        raise RuntimeError("All active pages should have been released")
    ids = [(e.request_id, e.index, e.token_id, e.matched_tokens) for e in events]
    return ids, torch.tensor([e.logprob for e in events])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(314)
    config = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(config).to(args.device).eval()
    images = torch.rand(3, 16, 32), torch.rand(3, 16, 16)
    expected, scores = replay(model, *images, False)
    actual, observed = replay(model, *images, True)
    if expected != actual:
        raise RuntimeError("Packed inference changed matches, delivery order or greedy output")
    torch.testing.assert_close(observed, scores, atol=3e-5, rtol=0)
    print("Verified", len(actual), "tokens and scores")


if __name__ == "__main__":
    main()
