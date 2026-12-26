"""Train and verify a tiny Qwen3.5 MoE model with synthetic, pretokenized inputs.

https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
"""

import torch

from coai.generation.prefix import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_5_moe_vl import (
    Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration, Qwen3_5MoeProcessor, Video,
)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(35)
    config = Qwen3_5MoeConfig(mtp_num_hidden_layers=1)
    model = Qwen3_5MoeForConditionalGeneration(config)
    pack = Qwen3_5MoeProcessor(config)
    rows = [
        [[7], torch.randn(3, 16, 24), [9, 10]],
        [[8], Video(torch.randn(3, 3, 8, 16), timestamps=[[4], [6]]), [10]],
        [[5, 7, 8]],
    ]

    # Score only the answers. Balance the main decoder over all visible inputs.
    batch = pack(rows, answers=[[11, 12], [13, 14, 15], [16, 17]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    result = model.training_loss(**batch, output_router_logits=True, mtp_weight=.1, vocab_chunk_size=32)
    result.loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    print("Supervised text targets", result.language_targets)
    print("Text, routing and draft losses", *(round(x.item(), 5) for x in (
        result.language_loss, result.aux_loss, result.draft_loss,
    )))

    model.eval()
    prompt = pack(rows, return_mm_token_type_ids=True)
    with torch.no_grad():
        details = model.inspect(**prompt, output_router_logits=True, logits_to_keep=1)
        visible = prompt["attention_mask"].flatten()
        scores = details.router_logits[0][visible]
        selected = scores.topk(config.text_config.num_experts_per_tok, dim=-1).indices
        print("First-layer assignments", torch.bincount(selected.flatten(), minlength=scores.size(1)).tolist())

    candidates = torch.randint(1, 30, (len(rows), 2, 4))
    report = MultimodalHarness(model).verify(prompt, candidates)
    if not report.passed:
        raise AssertionError(report)
    print("Maximum cached token log-probability error", report.max_log_prob_error)

    cache = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16, block_size=4)
    options = dict(max_new_tokens=4, prefix_cache=cache, namespace="example")
    cold = model.generate(**prompt, **options)
    warm = model.generate(**prompt, **options)
    torch.testing.assert_close(cold, warm)
    print("Generated text token IDs", warm[:, prompt["input_ids"].size(1):].tolist())


if __name__ == "__main__":
    main()
