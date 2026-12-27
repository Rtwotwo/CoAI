"""Plan questions about a landscape and portrait without a square canvas.

The registered media budget holds two inputs. The shared queue below has
room for token IDs and masks only. A private queue is used as an oracle.
https://docs.vllm.ai/en/latest/design/mm_processing/
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/processing_pixtral.py
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.generation.prefix.profiling import profile_prefix
from coai.inference import ContinuousBatcher, ContinuousLimits


def replay(model, images, *, shared):
    """Return the full greedy output, including the logical prefix length."""
    limits = ContinuousLimits(8 << 20, resident_bytes=2 << 20,
                              max_waiting_bytes=2048 if shared else 1 << 20)
    server = ContinuousBatcher(
        model, limits, decode_backend="paged", page_size=8,
        plan_on_cpu=True, share_prefix_pages=True, direct_suffix=True,
        batch_vision=True, vision_cache_bytes=1 << 20,
        max_prepared_image_bytes=8192, reuse_image_spans=True, share_queued_images=shared,
    )
    try:
        wide, tall = [server.prepare_image(image, namespace="gallery") for image in images]
        answers = []
        prefix = [41] * 32
        for name, row in (("first", [prefix, wide, [42], tall, [43]]),
                          ("edit", [prefix, tall, [42], wide, [43]])):
            with profile_prefix("cpu") as trace:
                server.submit(name, row, namespace="gallery", max_new_tokens=3, stop_token_ids=())
            queue = server.info().waiting_bytes
            print(f"{name}  join={trace.media_assembly_bytes} B  queue={queue} B")
            if bool(trace.media_assembly_bytes) == shared:
                raise AssertionError("Unexpected media join")
            while not server.idle:
                for event in server.step():
                    answers.append((event.token_id, event.logprob, event.matched_tokens))
        return answers
    finally:
        server.clear_namespace("gallery")


def main():
    torch.manual_seed(314)
    config = AutoConfig.for_model("mistral3")
    model = AutoModelForImageTextToText.from_config(config).eval()
    images = torch.rand(3, 8, 32), torch.rand(3, 32, 8)
    print("Private queue")
    reference = replay(model, images, shared=False)
    print("Shared queue")
    actual = replay(model, images, shared=True)
    if reference != actual or len(actual) != 6 or actual[3][2] != 32:
        raise AssertionError("The edit must preserve only the common text prefix")
    print("Six matching predictions. The edit reused 32 text tokens.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
