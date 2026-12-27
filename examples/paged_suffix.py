"""Compare an edit and a second image with and without contiguous KV restoration."""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def replay(model, image, second, direct):
    engine = ContinuousBatcher(
        model, ContinuousLimits(4 << 20, max_active=3),
        decode_backend="paged_cuda" if model.embedding.weight.is_cuda else "paged",
        page_size=7, share_prefix_pages=True, direct_suffix=direct,
    )
    original = [image, [44] * 40]
    edit = [image, [44] * 38 + [51, 52]]
    expanded = [*edit, second, [46] * 9]
    events = []
    for name, row in (("original", original), ("edit", edit), ("add-image", expanded)):
        engine.submit(name, row, namespace="album", max_new_tokens=5, stop_token_ids=())
        batch = engine.step()
        events.extend(batch)
        print(name, "matched", batch[-1].matched_tokens, "computed", engine.last_step.prefill_tokens)
        if name == "edit" and not engine.cancel("original"):
            raise RuntimeError("Expected the parent to still be active")
    while not engine.idle:
        events.extend(engine.step())
    pages = engine.page_info()
    if pages.partial_hits != 2 or pages.direct_hits != (2 if direct else 0):
        raise RuntimeError("Both edits should reuse an active prefix")
    if bool(pages.restored_columns) == direct or engine.info().active_kv_bytes:
        raise RuntimeError("Unexpected prefix copy or outstanding KV lease")
    print("direct", direct, "restored", pages.restored_columns, "suffix", pages.direct_columns)
    return [(e.request_id, e.index, e.token_id) for e in events], torch.tensor([e.logprob for e in events])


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
        raise RuntimeError("Direct suffix attention changed greedy tokens or delivery order")
    torch.testing.assert_close(observed, scores, rtol=0, atol=3e-5)
    print("Verified", len(actual), "tokens and scores")


if __name__ == "__main__":
    main()
