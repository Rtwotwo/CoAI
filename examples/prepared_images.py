"""Ask three questions about two images, including a mixed raw/registered prompt.

This example uses small random weights and token IDs for a deterministic
equivalence check. See docs/prepared_images.md for the checkpoint replay.
"""

import argparse

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.inference import ContinuousBatcher, ContinuousLimits


def compare(device="cpu"):
    torch.manual_seed(314)
    config = AutoConfig.for_model("llava")
    model = AutoModelForImageTextToText.from_config(config).eval().to(device)
    portrait, detail = torch.rand(2, 3, 16, 16)
    limits = ContinuousLimits(8 << 20, max_active=2, resident_bytes=2 << 20)

    def replay(prepare):
        server = ContinuousBatcher(
            model, limits, decode_backend="paged_cuda" if device == "cuda" else "paged",
            page_size=8, share_prefix_pages=True, plan_on_cpu=True, direct_suffix=True,
            batch_vision=True, vision_cache_bytes=1 << 20,
            max_prepared_image_bytes=1 << 20 if prepare else 0,
        )
        outputs = []
        try:
            image = server.prepare_image(portrait, namespace="album") if prepare else portrait
            rows = (
                [image, [41, 42]],
                [image, [41, 43]],
                [image, [44], detail, [45]],
            )
            for n, row in enumerate(rows):
                server.submit(str(n), row, namespace="album", max_new_tokens=3, stop_token_ids=())
                if prepare and n == len(rows) - 1:
                    # Already queued inputs retain their own copy.
                    if not server.release_image(image, namespace="album"):
                        raise RuntimeError("Lost the registered image")
                while not server.idle:
                    for event in server.step():
                        outputs.append((event.request_id, event.token_id, event.logprob, event.matched_tokens))
            print(server.prepared_image_info())
            print(server.vision_info())
        finally:
            server.clear_namespace("album")
        return outputs

    expected, actual = replay(False), replay(True)
    if actual != expected or len(actual) != 9:
        raise AssertionError("Token IDs, log probabilities or matched prefix lengths changed")
    print("All nine predictions match across raw and prepared prompts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(1)
    compare(args.device)
