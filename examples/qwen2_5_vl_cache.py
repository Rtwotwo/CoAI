"""Reuse video projections for collection, then train from fresh visual inputs.

Run with python examples/qwen2_5_vl_cache.py. All tensors are synthetic.
Qwen2.5-VL https://arxiv.org/abs/2502.13923
Feedback-conditioned policy updates https://arxiv.org/abs/2601.20802
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen2_5_VLProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen2_5_vl import Video
from coai.rl import multimodal_sdpo_loss, sample_multimodal_answers


def main():
    torch.manual_seed(2025)
    cfg = AutoConfig.for_model("qwen2_5_vl")
    model = AutoModelForImageTextToText.from_config(cfg)
    processor = Qwen2_5_VLProcessor(cfg)
    harness = MultimodalHarness(model)
    store = MultimodalPrefixCache(model, block_size=4, max_bytes=1 << 20, max_feature_bytes=1 << 18)
    frames = torch.randn(5, 3, 16, 24)
    edited = frames.clone()
    edited[3].neg_()

    def pack(video, seconds, question, answers=None):
        return processor([[[1, 2], Video(video, seconds), question]], answers=answers)

    prompt = pack(frames, 1., [4, 7])
    options = dict(prefix_cache=store, namespace="tutorial")
    for name, inputs in (
        ("cold", prompt), ("question", pack(frames, 1., [5, 8])),
        ("interval", pack(frames, 3., [4, 7])), ("edited frame", pack(edited, 1., [4, 7])),
    ):
        result = harness.prepare(inputs, **options)
        torch.testing.assert_close(result.logits, harness.prepare(inputs).logits, atol=1e-5, rtol=3e-5)
        print(name, result.reuse)
    assert (result.reuse.projected_hits, result.reuse.projected_misses) == (2, 1)

    prefix = harness.prepare(prompt, **options)
    paths = harness.fork(prefix, torch.tensor([[6], [8], [9]]))
    outputs = harness.generate_branches(paths, [1, 4, 2], eos_token_id=[])
    print("Independent text completions", outputs.tokens.tolist())

    # Use untruncated sampling at the same temperature as the SDPO loss.
    answers = sample_multimodal_answers(model, prompt, temperature=.8, max_new_tokens=4, **options)
    student = pack(frames, 1., [4, 7], answers)
    # The extra text IDs stand in for verifier feedback received after sampling.
    teacher = pack(frames, 1., [4, 7, 17, 21], answers)
    optimizer = torch.optim.SGD(model.parameters(), lr=.001)
    optimizer.zero_grad(set_to_none=True)
    objective = multimodal_sdpo_loss(model, student, teacher, temperature=.8)
    objective.loss.backward()
    gradient = model.model.visual.patch_embed.proj.weight.grad
    assert gradient is not None and gradient.norm() > 0
    optimizer.step()
    refreshed = harness.prepare(prompt, **options)
    assert refreshed.reuse.matched_tokens == (0,) and store.info().invalidations == 1
    print("SDPO answer tokens", objective.tokens, "vision gradient norm", gradient.norm().item())


if __name__ == "__main__":
    main()
