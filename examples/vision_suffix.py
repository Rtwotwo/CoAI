"""Compare image deduplication and projection reuse on a tiny Qwen3-VL."""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def run(model, images, *, batch, retain):
    device = model.embedding.weight.device
    engine = ContinuousBatcher(
        model, ContinuousLimits(8 << 20, max_active=4), page_size=8,
        decode_backend="paged_cuda" if device.type == "cuda" else "paged",
        share_prefix_pages=True, direct_suffix=True, batch_shared_prefill=True, batch_suffix=True,
        batch_vision=batch, vision_cache_bytes=(1 << 20) if retain else 0,
    )
    prefix = [44] * 65
    outputs = {}
    try:
        engine.submit("parent", [prefix + [49]], namespace="demo", max_new_tokens=6, stop_token_ids=())
        engine.step()
        for wave in range(2):
            for i, image in enumerate(images):
                key = f"{wave}.{i}"
                outputs[key] = []
                row = [prefix + [50 + wave * 3 + i], image, [42] * (i + 1)]
                engine.submit(key, row, namespace="demo", max_new_tokens=2, stop_token_ids=())
            for _ in range(2):
                for event in engine.step():
                    if event.request_id != "parent":
                        outputs[event.request_id].append(event.token_id)
            if batch:
                print(f"wave={wave}", engine.vision_info())
        assert engine.cancel("parent")
        assert all(len(tokens) == 2 for tokens in outputs.values())
        if batch:
            work = engine.vision_info()
            assert work.batches == (1 if retain else 2)
            assert work.hits == (3 if retain else 0)
            assert work.coalesced == (1 if retain else 2)
    finally:
        engine.clear_namespace("demo")
    assert engine.idle and not engine.info().active_kv_bytes
    if batch:
        assert engine.vision_info().tensor_bytes == 0
    return outputs


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.manual_seed(314)
    config = AutoConfig.for_model("qwen3_vl")
    model = AutoModelForImageTextToText.from_config(config).eval().to(args.device)
    a, b = torch.rand(3, 16, 16), torch.rand(3, 16, 32)
    images = [a, b, a.clone()]
    expected = run(model, images, batch=False, retain=False)
    for retain in (False, True):
        assert run(model, images, batch=True, retain=retain) == expected
    print("Matched both edit waves", expected)


if __name__ == "__main__":
    main()
