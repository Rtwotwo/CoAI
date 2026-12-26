"""Native PrefixLM visibility, generation, feature reuse and gradient tests."""

from dataclasses import replace

import pytest
import torch

from coai import AutoConfig, AutoModel, AutoModelForImageTextToText, PaliGemmaProcessor
from coai.generation import MultimodalPrefixCache
from coai.harness import MultimodalHarness
from coai.models.vision_language.paligemma import PaliGemmaModel, prefix_lm_mask


def build(kind="gemma", device="cpu", **kwargs):
    torch.manual_seed(127)
    cfg = AutoConfig.for_model(
        "paligemma", text_config=dict(model_type=kind, sliding_window=2, query_pre_attn_scalar=32,
                                      attn_logit_softcapping=2.), **kwargs,
    )
    return AutoModelForImageTextToText.from_config(cfg).to(device).eval(), PaliGemmaProcessor(cfg)


def test_prefix_mask_definition():
    valid = torch.tensor([[False, True, True, True, True, True]])
    prefix = torch.tensor([[False, True, True, False, False, False]])
    allowed = prefix_lm_mask(valid, prefix, 6)
    assert allowed[0, 0, 1].tolist() == [False, True, True, False, False, False]
    assert allowed[0, 0, 4].tolist() == [False, True, True, True, True, False]
    assert torch.equal(prefix_lm_mask(valid, prefix, 2), allowed[:, :, -2:])
    assert prefix_lm_mask(valid, prefix, 1, window=2)[0, 0, 0].tolist() == [
        False, True, True, False, True, True,
    ]


@pytest.mark.parametrize("kind", ["gemma", "gemma2"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_bidirectional_prompt_private_answers_and_multistep_decode(kind, device):
    model, p = build(kind, device)
    images = [torch.rand(2, 3, 16, 16), None, torch.rand(3, 16, 16)]
    queries = [[3, 4], [5], [6, 7, 8]]
    prompt = p(queries, images, device=device)
    ids = torch.tensor([[4, 8, 2], [5, 6, 1], [9, 9, 4]], device=device)
    batch = p(queries, images, answers=ids.tolist(), device=device)
    batch.pop("labels")
    trace = model.model.inspect(**batch, output_attentions=True, output_hidden_states=True)
    assert trace.position_ids[0, 0] == 1
    assert trace.attentions[0][0, :, 0, -4].min() > 0
    assert not trace.attentions[0][0, :, 0, -3:].any()
    assert len(trace.hidden_states) == model.config.text_config.num_hidden_layers + 1
    changed = batch["input_ids"].clone()
    changed[:, -1] = 67
    other = model.model(**{**batch, "input_ids": changed})
    torch.testing.assert_close(trace.last_hidden_state[:, :-1], other[:, :-1])
    logits, snapshot = model.prefill(**prompt)
    chunk, extended = model.decode(ids, snapshot)
    single, state = model.decode(ids[:, :1], snapshot)
    tail, _ = model.decode(ids[:, 1:], state)
    torch.testing.assert_close(chunk, torch.cat((single, tail), 1), atol=6e-6, rtol=2e-5)
    full = model.lm_head(trace.last_hidden_state)
    torch.testing.assert_close(torch.cat((logits[:, None], chunk), 1), full[:, -4:], atol=6e-6, rtol=2e-5)
    assert extended.length == snapshot.length + 3
    assert torch.equal(snapshot.next_position + 3, extended.next_position)
    assert snapshot.kv.layers[0]["key"].size(1) == 2
    choices = torch.stack([ids, ids + 20, ids + 33], 1)
    sizes = torch.tensor([[2, 1, 3], [1, 3, 2], [3, 3, 3]], device=device)
    report = MultimodalHarness(model, chunk_size=2).verify(prompt, choices, sizes)
    assert report.passed and report.max_shared_log_prob_error < 8e-6
    assert report.prefix.visual_tokens == (32, 0, 16)
    out = model.generate(**prompt, max_new_tokens=4)
    assert not (out[:, prompt["input_ids"].size(1):] == model.config.image_token_id).any()


@pytest.mark.parametrize("kind", ["gemma", "gemma2"])
def test_checkpointed_tiled_loss_and_native_reload(tmp_path, kind):
    model, p = build(kind, image_token_index=128)
    assert isinstance(AutoModel.from_config(model.config), PaliGemmaModel)
    batch = p([[4, 5], [9]], [torch.rand(3, 16, 16), None], answers=[[7, 8, 1], [3]])
    tiled = AutoModelForImageTextToText.from_config(replace(model.config, gradient_checkpointing=True))
    tiled.load_state_dict(model.state_dict())
    plain = model.train().loss(**batch)
    actual = tiled.train().loss(**batch, vocab_chunk_size=19, token_chunk_size=2)
    torch.testing.assert_close(plain, actual)
    plain.backward()
    actual.backward()
    for left, right in zip(model.parameters(), tiled.parameters(), strict=True):
        assert left.grad is not None and right.grad is not None
        torch.testing.assert_close(left.grad, right.grad, atol=3e-5, rtol=3e-4)
    model.save_pretrained(tmp_path)
    restored = AutoModelForImageTextToText.from_pretrained(tmp_path)
    assert restored.config == model.config
    assert restored.lm_head.weight is restored.embedding.weight
    torch.testing.assert_close(restored.loss(**batch), plain)


def test_only_complete_prompts_share_language_kv_and_questions_can_share_vision():
    model, p = build("gemma2")
    store = MultimodalPrefixCache(model, max_bytes=1 << 20, block_size=2)
    images = torch.rand(2, 3, 16, 16)
    first = p([[3, 4]], [images])
    second = p([[3, 7]], [images])
    a = store.prefill(first, namespace="project")
    b = store.prefill(second, namespace="project")
    assert b.usage.matched_tokens == (0,)
    # The prompt ending changes the representation of the first patch
    # after layer zero. Reusing the unchanged image token IDs would fail.
    assert not torch.allclose(a.cache.kv.layers[1]["key"][:, :, 0], b.cache.kv.layers[1]["key"][:, :, 0])
    full = store.prefill(first, namespace="project")
    assert full.usage.matched_images == (2,) and not full.usage.computed_tokens
    torch.testing.assert_close(a.logits, full.logits)
    ids = torch.tensor([[10, 11]])
    torch.testing.assert_close(model.decode(ids, full.cache)[0], model.decode(ids, a.cache)[0])
    raw = p([[3], [4, 7], [1]], [images[0], images[[1, 0]], None])
    reference = model.generate(**raw, max_new_tokens=4)
    seen = []
    hook = model.model.vision_tower.register_forward_hook(lambda *args: seen.append(True))
    bank = model.prepare_images(images)
    batch = bank.questions(model, [[3], [4, 7], [1]], [[0], [1, 0], []])
    assert len(bank) == 2 and bank.nbytes == 2 * 16 * 64 * 4
    assert torch.equal(model.generate(**batch, max_new_tokens=4), reference)
    assert len(seen) == 1
    hook.remove()
    with pytest.raises(ValueError, match="index"):
        bank.questions(model, [[3]], [[2]])
    with torch.no_grad():
        model.model.multi_modal_projector.linear.weight.add_(1)
    with pytest.raises(ValueError, match="updated"):
        bank.questions(model, [[7]], [[0]])


def test_local_answer_geometry_and_malformed_spans():
    model, p = build("gemma2", local_answer_window=True)
    prompt = p([[3]], [torch.randn(3, 16, 16)])
    ids = torch.randint(3, 80, (1, 3, 8))
    assert MultimodalHarness(model).verify(prompt, ids).passed
    trace = model.model.inspect(**prompt, use_cache=True)
    _, extended = model.decode(ids[:, 0], trace.past_key_values)
    assert not extended.prefix[:, -8:].any()
    with pytest.raises(ValueError, match="original prompt"):
        model.branch_logits(ids, extended)
    wrong = prompt["input_ids"].clone()
    wrong[0, 0] = 9
    with pytest.raises(ValueError, match="complete image"):
        model(**{**prompt, "input_ids": wrong})
    wrong = prompt["token_type_ids"].clone()
    wrong[0, -2] = 1
    with pytest.raises(ValueError, match="contiguous"):
        model(**{**prompt, "token_type_ids": wrong})
    with pytest.raises(ValueError, match="count"):
        model(**{**prompt, "pixel_values": prompt["pixel_values"].repeat(2, 1, 1, 1)})
    with pytest.raises(ValueError, match="no|No"):
        model.loss(**prompt, labels=prompt["input_ids"])
    with pytest.raises(ValueError, match="text"):
        model.decode(torch.tensor([[model.config.image_token_id]]), trace.past_key_values)


@pytest.mark.parametrize("tile", [1, 7, 128])
def test_softcap_tiles_match_full_scores_and_backward(tile):
    reference, p = build("gemma2")
    tiled = AutoModelForImageTextToText.from_config(replace(reference.config, attention_tile_size=tile))
    tiled.load_state_dict(reference.state_dict())
    images = torch.randn(2, 3, 16, 16)
    batch = p([[4], [5, 7, 9]], images, answers=[[6, 5], [6, 5, 9]])
    loss = reference.train().loss(**batch)
    other = tiled.train().loss(**batch)
    torch.testing.assert_close(loss, other)
    loss.backward()
    other.backward()
    for x, y in zip(reference.parameters(), tiled.parameters(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=2e-5, rtol=3e-4)
    prompt = p([[4], [5, 7, 9]], images)
    expected, _ = reference.eval().prefill(**prompt)
    actual, _ = tiled.eval().prefill(**prompt)
    torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="positive"):
        replace(reference.config, attention_tile_size=0)
