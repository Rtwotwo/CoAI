"""Run mixed prompts and reuse independent frame projections on a tiny CPU model.

https://huggingface.co/llava-hf/LLaVA-NeXT-Video-7B-hf
"""

import torch

from coai.models.vision_language.llava_next_video import (
    LlavaNextVideoConfig, LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor,
)


@torch.no_grad()
def main():
    """Verify frame reordering, projected replay and incremental text decoding."""
    torch.manual_seed(31)
    config = LlavaNextVideoConfig()
    processor = LlavaNextVideoProcessor(config)
    model = LlavaNextVideoForConditionalGeneration(config).eval()

    # These inputs already use normalized CLIP coordinates. A clip is TCHW.
    image = torch.randn(3, 11, 28)
    frames = torch.randn(3, 3, 16, 16)
    rows = [[[1], image, [7], frames, [8]], [[1], frames[[2, 0]], [9]], [[1, 4]]]
    prompt = processor(rows)
    direct, _ = model.prefill(**prompt)

    # Project the three distinct video frames once, in arbitrary batch order.
    projected = model.encode_video_frames(frames[[2, 0, 1]])
    replay = dict(prompt)
    replay.pop("pixel_values_videos")
    replay["video_hidden_states"] = projected[[1, 2, 0, 0, 1]]
    next_logits, cache = model.prefill(**replay)
    torch.testing.assert_close(next_logits, direct, atol=1e-6, rtol=1e-5)

    tokens = torch.tensor([[5], [6], [7]])
    logits, extended = model.decode(tokens, cache)
    print("Real frames per clip", prompt["video_frame_counts"].tolist())
    print("Projected frames", tuple(projected.shape))
    print("KV lengths before and after one text token", cache.length, extended.length)
    print("Next-token logits", tuple(logits.shape))
    generated = model.generate(**replay, max_new_tokens=3, eos_token_id=[])
    print("Generated text IDs from random weights", generated[:, -3:].tolist())


if __name__ == "__main__":
    main()
