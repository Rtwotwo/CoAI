"""Compare shared PaliGemma answers with dense PrefixLM attention and fresh prompts.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/paligemma/modeling_paligemma.py
https://arxiv.org/abs/2402.05099
"""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, PaliGemmaProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.models.vision_language.paligemma import PaliGemmaCache


CASES = [("gemma", None), ("gemma2", None), ("gemma2", 1), ("gemma2", 3)]


def build(kind, window=None, device="cpu"):
    torch.manual_seed(517)
    config = AutoConfig.for_model(
        "paligemma", local_answer_window=window is not None,
        text_config=dict(model_type=kind, query_pre_attn_scalar=32, attn_logit_softcapping=0.5,
                         sliding_window=window or 4096),
    )
    model = AutoModelForImageTextToText.from_config(config).to(device).eval()
    return model, PaliGemmaProcessor(config)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=3e-5)


@pytest.mark.parametrize("kind,window", CASES)
def test_candidate_logits_and_fresh_kv(kind, window):
    model, processor = build(kind, window)
    prompt = processor([[4], [5, 6]], [None, torch.randn(3, 16, 16)])
    _, cache = model.prefill(**prompt)
    ids = torch.randint(3, 80, (2, 2, 5), dtype=torch.int32)
    sizes = torch.tensor([[1, 5], [4, 2]])
    valid = torch.arange(5) < sizes[..., None]
    logits = model.branch_logits(ids, cache, attention_mask=valid, tile_size=2)
    projected = []
    handle = model.lm_head.register_forward_pre_hook(lambda _, args: projected.append(args[0].shape))
    try:
        result = model.branch_prefill(ids, cache, attention_mask=valid, tile_size=2)
    finally:
        handle.remove()
    assert projected == [(4, model.config.text_config.hidden_size)]
    dense, state = model.decode(ids.flatten(0, 1), cache.select(torch.tensor([0, 0, 1, 1])),
                                attention_mask=valid.flatten(0, 1))
    close(logits.flatten(0, 1), dense)
    close(result.logits.flatten(0, 1), dense[torch.arange(4), sizes.flatten() - 1])
    assert result.limits == (None,) * len(state.kv.layers)
    for fresh, layer in zip(result.layers, state.kv.layers, strict=True):
        for name in ("key", "value"):
            close(fresh[name], layer[name][:, :, cache.length:])
    assert MultimodalHarness(model).verify(prompt, ids.masked_fill(~valid, -100), sizes).passed


@pytest.mark.parametrize("kind,window", CASES)
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@torch.no_grad()
def test_repeated_parents_and_ragged_owners_match_recomputation(kind, window, paged, device):
    model, processor = build(kind, window, device)
    harness = MultimodalHarness(model, chunk_size=3)
    questions = [[5], [6, 7]]
    images = [torch.randn(3, 16, 16, device=device), None]
    prompt = processor(questions, images, device=device)
    prefix = harness.prepare(prompt)
    if paged:
        store = MultimodalPrefixCache(model, max_bytes=1 << 20, packed_kv=True)
        harness.prepare(prompt, prefix_cache=store, namespace="answers")
        prefix = harness.prepare(prompt, prefix_cache=store, namespace="answers")
        assert prefix.reuse.computed_tokens == 0
    assert isinstance(prefix.cache, PaliGemmaCache)
    options = dict(page_size=2, max_pages=32) if paged else {}
    ids = torch.tensor([[3, 4, 5, 6, 7], [8, 9, -100, -100, -100], [10, -100, -100, -100, -100]], device=device)
    roots = harness.fork(prefix, ids, [5, 2, 1], owners=[0, 1, 0], tile_size=2, **options)
    tails = ids.new_tensor([[11, 12, -100], [13, 14, 15], [16, -100, -100], [17, 18, -100]])
    children = harness.advance(roots, tails, [2, 3, 1, 2], parents=[2, 0, 1, 0], tile_size=2)
    batch = harness.advance(children, ids.new_tensor([[19], [20], [21], [22]]), parents=[2, 3, 0, 1])
    answers = [[8, 9, 16, 19], [3, 4, 5, 6, 7, 17, 18, 20], [10, 11, 12, 21], [3, 4, 5, 6, 7, 13, 14, 15, 22]]
    assert batch.owners == (1, 0, 0, 0)
    assert batch.lengths == tuple(map(len, answers))
    assert batch.private_kv_bytes == sum(batch.lengths) * prefix.cache.kv.nbytes // prompt["input_ids"].numel()
    for i, (owner, answer) in enumerate(zip(batch.owners, answers, strict=True)):
        row = prefix.cache.select(ids.new_tensor([owner]))
        dense, expected = model.decode(ids.new_tensor([answer]), row)
        state = batch.materialize(model, i)
        assert isinstance(state, PaliGemmaCache)
        assert state.length == row.length + len(answer)
        assert state.next_position.item() == row.key_mask.sum().item() + len(answer) + 1
        assert torch.equal(state.key_mask, expected.key_mask)
        assert torch.equal(state.prefix, expected.prefix)
        close(state.kv.layers, expected.kv.layers)
        close(batch.logits[i], dense[0, -1])

        # Re-encode the unpadded owner, including a follow-up beyond the local window.
        full = processor([questions[owner]], [images[owner]], answers=[answer + [23, 24]], device=device)
        full.pop("labels")
        trace = model.model.inspect(**full, use_cache=True)
        logits = model.lm_head(trace.last_hidden_state)
        close(batch.logits[i], logits[0, -3])
        follow, extended = model.decode(ids.new_tensor([[23, 24]]), state)
        close(follow, logits[:, -2:])
        for layer, reference in zip(extended.kv.layers, trace.past_key_values.kv.layers, strict=True):
            for name in ("key", "value"):
                close(layer[name][:, :, extended.key_mask[0]], reference[name])

    batch.materialize(model, 0).prefix.zero_()
    assert batch.materialize(model, 0).prefix.any()
    assert torch.equal(prefix.cache.prefix, prompt["attention_mask"])


def test_scoring_masks_and_cacheable_answer_boundaries():
    model, processor = build("gemma2", 2)
    _, cache = model.prefill(**processor([[4, 5]]))
    ids = torch.tensor([[[6, 7, 8]]])
    gap = torch.tensor([[[True, False, True]]])
    scored = model.branch_logits(ids, cache, attention_mask=gap)
    dense, extended = model.decode(ids[:, 0], cache, attention_mask=gap[:, 0])
    close(scored[:, 0], dense)
    for mask in (gap, ~gap, torch.zeros_like(gap)):
        with pytest.raises(ValueError, match="right padded"):
            model.branch_prefill(ids, cache, attention_mask=mask)
    for mask in (gap.long(), gap[:, 0]):
        with pytest.raises(ValueError, match="candidate mask"):
            model.branch_prefill(ids, cache, attention_mask=mask)
    with pytest.raises(ValueError, match="original prompt"):
        model.branch_prefill(ids, extended)
    with pytest.raises(ValueError, match="text tokens"):
        model.branch_prefill(ids.fill_(model.config.image_token_id), cache)


@pytest.mark.parametrize("kind,window", [("gemma", None), ("gemma2", 2)])
def test_page_rollback_preserves_packed_prompt_and_answer(kind, window):
    model, processor = build(kind, window)
    harness = MultimodalHarness(model, chunk_size=1)
    prompt = processor([[3]], [torch.randn(3, 16, 16)])
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, packed_kv=True)
    harness.prepare(prompt, prefix_cache=store, namespace="retry")
    prefix = harness.prepare(prompt, prefix_cache=store, namespace="retry")
    assert prefix.reuse.computed_tokens == 0
    root = harness.fork(prefix, torch.tensor([[4, 5, 6]]), page_size=2, max_pages=2)
    before = root.page_stats
    # The first child can extend the last page. Its sibling needs an unavailable copy.
    with pytest.raises(MemoryError, match="max_pages"):
        harness.advance(root, torch.tensor([[7], [8]]), parents=[0, 0])
    assert root.page_stats == before
    retry = harness.advance(root, torch.tensor([[9]]))
    state = retry.materialize(model, 0)
    expected, dense = model.decode(torch.tensor([[4, 5, 6, 9]]), prefix.cache)
    close(retry.logits, expected[:, -1])
    close(state.kv.layers, dense.kv.layers)
    assert torch.equal(state.prefix, dense.prefix)
    mask = torch.cat((state.key_mask, torch.tensor([[False, True]])), 1)
    output = model.model.inspect(torch.tensor([[10, 11]]), past_key_values=state, attention_mask=mask, use_cache=True)
    assert output.position_ids.tolist() == [[1, state.next_position.item()]]
    assert torch.equal(output.past_key_values.key_mask, mask)
    assert not output.past_key_values.prefix[:, -6:].any()
    mask[:, 0] = False
    with pytest.raises(ValueError, match="cached padding"):
        model.decode(torch.tensor([[10, 11]]), state, attention_mask=mask)


@pytest.mark.parametrize("kind", ["gemma", "gemma2"])
@torch.no_grad()
def test_materialized_branch_matches_transformers_prefix_lm(kind):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "4.57.3":
        pytest.skip("Requires Transformers 4.57.3")
    model, processor = build(kind)
    config = hf.PaliGemmaConfig.from_dict(model.config.to_transformers_dict())
    config._attn_implementation = "eager"
    reference = hf.PaliGemmaForConditionalGeneration(config).eval()
    model.load_state_dict(reference.state_dict())
    harness = MultimodalHarness(model)
    images = torch.randn(1, 3, 16, 16)
    prefix = harness.prepare(processor([[3, 4]], images))
    roots = harness.fork(prefix, torch.tensor([[5, 6], [7, 8]]))
    child = harness.advance(roots, torch.tensor([[9, 10]]), parents=[1])
    state = child.materialize(model, 0)
    # Upstream uses labels and token types together to select its PrefixLM mask.
    full = processor([[3, 4]], images, answers=[[7, 8, 9, 10]])
    expected = reference(**full, use_cache=True)
    close(child.logits, expected.logits[:, -1])
    assert expected.past_key_values.get_seq_length() == state.length
    for index, layer in enumerate(state.kv.layers):
        key, value = expected.past_key_values[index]
        close(layer["key"], key)
        close(layer["value"], value)
