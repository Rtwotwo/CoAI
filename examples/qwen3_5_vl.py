"""Run a multimodal training step, generate text and check a repeated prompt.

Architecture https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
Inputs and weights are synthetic. The demo does not contact the Hub.
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, Qwen3_5Processor
from coai.generation.prefix import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_5_vl import Video
from coai.optim import build_optimizer


def main():
    torch.manual_seed(35)
    torch.set_num_threads(1)
    config = AutoConfig.for_model("qwen3_5", mtp_num_hidden_layers=1)
    model = AutoModelForImageTextToText.from_config(config)
    pack = Qwen3_5Processor(config)
    rows = [
        [[8], torch.rand(3, 16, 24), [5, 6]],
        [[4], Video(torch.rand(3, 3, 16, 16), timestamps=[[8], [9]]), [11]],
        [[5, 6, 7]],
    ]
    train = pack(rows, answers=[[12, 13, 14], [8, 9], [18, 19, 20]])
    optimizer = build_optimizer(
        model, lr=1e-4, module_lrs={"model.visual": 1e-5, "model.visual.merger": 2e-4},
        backend="foreach", foreach_max_bytes=2 ** 20,
    )
    loss = model.training_loss(**train, mtp_weight=.1, vocab_chunk_size=32)
    loss.loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print("Text targets", loss.language_targets, "draft targets", loss.draft_targets)

    model.eval()
    prompt = pack(rows, return_mm_token_type_ids=True)
    answers = torch.randint(3, 32, (3, 2, 4))
    report = MultimodalHarness(model).verify(prompt, answers)
    if not report.passed:
        raise AssertionError(report)
    print("Maximum token log-probability error", report.max_log_prob_error)

    store = MultimodalPrefixCache(model, max_bytes=2 ** 20, block_size=4, max_feature_bytes=2 ** 16)
    options = dict(max_new_tokens=4, prefix_cache=store, namespace="example")
    cold = model.generate(**prompt, **options)
    warm = model.generate(**prompt, **options)
    torch.testing.assert_close(cold, warm)
    print("Cold and warm generated token IDs agree", warm[:, prompt["input_ids"].size(1):].tolist())


if __name__ == "__main__":
    main()
