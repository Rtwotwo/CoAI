"""Branch a PaliGemma 2 PrefixLM answer and inspect the page-table updates.

Run with python examples/paligemma_branches.py. A seeded, randomly
initialized model checks physical cache contents without downloading
weights. The shared context is bidirectional, the answers are causal.

PaliGemma 2 https://arxiv.org/abs/2412.03555
Paged KV https://arxiv.org/abs/2309.06180
"""

import torch

from coai import AutoConfig, AutoModelForImageTextToText, PaliGemmaProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.nn.page_metadata import profile_page_tables


@torch.no_grad()
def main():
    torch.manual_seed(1205)
    config = AutoConfig.for_model("paligemma", text_config={"model_type": "gemma2"})
    model = AutoModelForImageTextToText.from_config(config).eval()
    processor = PaliGemmaProcessor(config)
    prompt = processor([[7, 4], [6]], [torch.randn(3, 16, 16), None])
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, packed_kv=True)
    harness = MultimodalHarness(model)
    harness.prepare(prompt, prefix_cache=store, namespace="example")
    prefix = harness.prepare(prompt, prefix_cache=store, namespace="example")
    assert prefix.reuse.computed_tokens == 0

    # The first owner has an image. The second is a left-padded text prompt.
    ids = torch.randint(5, 97, (2, 47))
    root = harness.fork(prefix, ids, [47, 23], owners=[0, 1], page_size=4,
                        max_pages=32, table_mode="incremental")
    parents = [0, 1, 0]
    additions = torch.tensor([[11], [19], [8]])
    plan = root.plan_advance([1] * len(parents), parents=parents)
    assert plan.fits
    with profile_page_tables() as counters:
        children = harness.advance(root, additions, parents=parents)
    assert counters["reused_ids"] > 0
    print("New and inherited page IDs", counters["encoded_ids"], counters["reused_ids"])
    print("Metadata payload bytes", counters["encoded_bytes"])
    print("Resident table bytes", children.table_bytes)
    print("Private KV copied in bytes", children.page_stats.copied_bytes)

    for i, parent in enumerate(parents):
        state = children.materialize(model, i)
        assert not state.prefix[:, prefix.cache.length:].any()
        assert torch.equal(state.prefix[:, :prefix.cache.length], prefix.cache.key_mask[parent:parent + 1])
        # Decode the entire answer in one pass as a control.
        initial = prefix.cache.select(torch.tensor([parent]))
        answer = torch.cat((ids[parent, :root.lengths[parent]], additions[i]))[None]
        scores, reference = model.decode(answer, initial)
        torch.testing.assert_close(children.logits[i], scores[0, -1], atol=2e-5, rtol=3e-5)
        torch.testing.assert_close(state.kv.layers, reference.kv.layers, atol=2e-5, rtol=3e-5)

    generated = harness.generate_branches(children, [3, 2, 1], eos_token_id=[])
    print("Generated text IDs", generated.tokens.tolist())
    print("All PrefixLM boundaries and KV rows matched.")


if __name__ == "__main__":
    main()
