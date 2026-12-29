"""Compare CPU and device planning for one live album and two follow-up questions."""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.harness.kv.prefix_planning import TransferProbe
from coai.inference import ContinuousBatcher, ContinuousLimits


def compare(model, first, second, *, host):
    device = model.embedding.weight.device
    engine = ContinuousBatcher(
        model, ContinuousLimits(8 << 20, max_active=3),
        decode_backend="paged_cuda" if device.type == "cuda" else "paged",
        page_size=8, share_prefix_pages=True, direct_suffix=True, batch_suffix=True,
        batch_vision=True, vision_cache_bytes=1 << 20, plan_on_cpu=host,
    )
    prefix = [44] * 65
    events = []
    try:
        engine.submit("original", [first, prefix + [50]], namespace="album",
                      max_new_tokens=5, stop_token_ids=())
        events.extend(engine.step())
        with TransferProbe() as submission:
            for i, image in enumerate((second, second.clone())):
                row = [first, prefix + [51 + i], image, [35] * (i + 1)]
                engine.submit(f"edit-{i}", row, namespace="album", max_new_tokens=3, stop_token_ids=())
        if host:
            assert not any(submission.report().values())
        results = engine.step()
        assert all(event.matched_tokens > 0 for event in results[1:])
        events.extend(results)
        assert engine.cancel("original")
        while not engine.idle:
            events.extend(engine.step())
        info = engine.vision_info()
        assert info.coalesced == 1 and info.misses == 2
        print("Host planning" if host else "Device planning", submission.report())
        return [(e.request_id, e.token_id, e.matched_tokens) for e in events]
    finally:
        engine.clear_namespace("album")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.manual_seed(314)
    config = AutoConfig.for_model("mistral3")
    model = AutoModelForImageTextToText.from_config(config).eval().to(args.device)
    images = (torch.rand(3, 16, 32), torch.rand(3, 16, 16))
    baseline = compare(model, *images, host=False)
    result = compare(model, *images, host=True)
    if result != baseline:
        raise AssertionError("Different greedy outputs or prefix matches")
    print("Request, token, matched prompt length", result)


if __name__ == "__main__":
    main()
