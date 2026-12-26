"""LoopVL prefix isolation, patch geometry and recurrent generation."""

import pytest
import torch
from torch.nn import functional as F

from coai import AutoConfig, AutoModelForImageTextToText, LoopVLForConditionalGeneration, LoopVLProcessor
from coai.harness import MultimodalHarness


def pair(device="cpu", **options):
    torch.manual_seed(341)
    config = AutoConfig.for_model("loopvl", **options)
    model = AutoModelForImageTextToText.from_config(config).to(device)
    assert isinstance(model, LoopVLForConditionalGeneration)
    # A neutral gate would hide an accidental dependency on future answers.
    with torch.no_grad():
        model.language_model.model.visual_gate.out_proj.weight.normal_(0, 0.25)
    return model.eval(), LoopVLProcessor(config)


def test_rectangular_axes_and_bidirectional_prompt():
    model, processor = pair()
    inputs = processor([[3, 4]], headers=[[1]], images=[[torch.randn(3, 8, 12)]])
    out = model.inspect(**inputs, output_invocations=True, use_cache=True, output_attentions=True)
    assert out.position_ids[:, 0].tolist() == [[0, 1, 1, 1, 2, 2, 2, 4, 5],
                                               [0, 1, 2, 3, 1, 2, 3, 4, 5]]
    cache = out.past_key_values
    assert cache.next_position.tolist() == [6]
    assert cache.kv.length == 9
    assert len(out.invocation_states) == 8 and len(out.visual_gates) == 2
    assert len(out.attentions) == 16
    for weights in out.attentions:
        assert (weights[:, :, 0, -1] > 0).all()
    for gate in out.visual_gates:
        assert (gate[:, 1:7] > 0).all() and not gate[:, [0, 7, 8]].any()
        assert not (gate[:, 1:7] == 1).all()
    step = model.inspect(torch.tensor([[5, 6]]), past_key_values=cache, output_invocations=True)
    assert not step.visual_gates
    assert step.position_ids.tolist() == [[[6, 7]], [[6, 7]]]


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@torch.no_grad()
def test_mixed_requests_candidate_parity_and_immutable_prefix(device):
    model, processor = pair(device)
    questions = [[3, 7], [11], [9, 8, 7]]
    images = [[torch.randn(3, 8, 12), torch.randn(3, 4, 8)], [], [torch.randn(3, 8, 8)]]
    batch = processor(questions, images=images, device=device)
    choices = torch.randint(3, 100, (3, 3, 5), device=device)
    lengths = torch.tensor([[5, 3, 2], [1, 4, 5], [2, 4, 3]], device=device)
    result = MultimodalHarness(model, chunk_size=2).verify(batch, choices, lengths)
    assert result.passed and result.max_shared_log_prob_error is not None
    initial, cache = model.prefill(**batch)
    keys = [layer["key"].clone() for layer in cache.kv.layers]
    assert len(keys) == model.config.text_config.num_hidden_layers
    branches = model.branch_logits(choices, cache, tile_size=2)
    rows = torch.tensor([2, 0, 2], device=device)
    fresh, new_cache = model.decode(choices[rows, 1], cache.select(rows))
    torch.testing.assert_close(fresh, branches[rows, 1], atol=8e-6, rtol=1e-4)
    assert torch.equal(new_cache.next_position, cache.next_position[rows] + 5)
    for layer, before in zip(cache.kv.layers, keys, strict=True):
        assert torch.equal(layer["key"], before)
    single = processor([questions[1]], device=device)
    torch.testing.assert_close(initial[1], model.prefill(**single)[0][0], atol=8e-6, rtol=1e-4)
    generated = model.generate(**batch, max_new_tokens=3)
    offset = batch["input_ids"].size(1)
    assert torch.equal(generated[:, :offset], batch["input_ids"])
    assert torch.equal(generated[:, offset], initial.argmax(1))
    assert (generated[:, offset:] < model.config.vocab_size).all()


def test_answer_loss_and_nonzero_visual_path():
    model, processor = pair(freeze_vision=False)
    model.train()
    image = torch.randn(3, 8, 12, requires_grad=True)
    batch = processor([[9, 7]], images=[[image]], headers=[[1]], answers=[[4, 5, 6]])
    labels = batch.pop("labels")
    first = model.inspect(**batch, output_invocations=True)
    other_ids = batch["input_ids"].clone()
    other_ids[:, -2:] = 32
    other = model.inspect(**{**batch, "input_ids": other_ids}, output_invocations=True)
    torch.testing.assert_close(first.visual_gates, other.visual_gates)
    torch.testing.assert_close(first.last_hidden_state[:, :-2], other.last_hidden_state[:, :-2])
    assert not torch.equal(first.last_hidden_state[:, -1], other.last_hidden_state[:, -1])
    ref = F.cross_entropy(model.output(first.last_hidden_state)[0, -4:-1], labels[0, -3:])
    loss = model.loss(**batch, labels=batch["input_ids"], vocab_chunk_size=17, backward_calls=5)
    torch.testing.assert_close(loss, ref)
    loss.backward()
    core = model.language_model.model
    for param in (image, core.visual_anchor.raw_alpha, core.visual_gate.out_proj.weight,
                  model.projector.fc1.weight, core.L_module.layers[0].self_attn.q_proj.weight):
        assert torch.isfinite(param.grad).all() and param.grad.norm() > 0


def test_image_bank_reordering_merge_and_invalidation():
    model, processor = pair()
    a, b = torch.randn(3, 8, 16), torch.randn(3, 16, 8)
    bank = model.prepare_images(**processor.images([a, b], merge_size=2))
    assert bank.grids == ((1, 2), (2, 1))
    one = model.prepare_images(**processor.images([a], merge_size=2))
    torch.testing.assert_close(bank.features[:2], one.features)
    questions = [[3, 8], [32, 5], [3, 8]]
    ready = processor(questions, image_features=bank.select([1, 0, 1]))
    raw = processor(questions, images=[[b], [a], [b]], merge_size=2)
    ref, cache = model.prefill(**raw)
    torch.testing.assert_close(model.prefill(**ready)[0], ref)
    torch.testing.assert_close(ref[0], ref[2])
    changed = processor([[3, 9]], image_features=bank.select([1]))
    assert not torch.allclose(model.prefill(**changed)[1].kv.layers[-1]["key"][0], cache.kv.layers[-1]["key"][0])
    with torch.no_grad():
        model.projector.fc1.weight.mul_(0.9)
    with pytest.raises(ValueError, match="Stale"):
        model.prefill(**ready)
    with pytest.raises(ValueError, match="Stale"):
        model.decode(torch.tensor([[1], [3], [4]]), cache)
    with pytest.raises(ValueError, match="evaluation"):
        model.train().prepare_images(**processor.images([a]))


@pytest.mark.parametrize("safe", [False, True])
def test_model_roundtrip(tmp_path, safe):
    model, processor = pair()
    if safe:
        pytest.importorskip("safetensors.torch")
        model.save_safetensors(tmp_path, max_shard_bytes=131072)
    else:
        model.save_pretrained(tmp_path)
    restored = AutoModelForImageTextToText.from_pretrained(tmp_path)
    batch = processor([[4, 5]], images=[[torch.randn(3, 8, 4)]])
    torch.testing.assert_close(restored(**batch), model(**batch))
    assert not restored.training and restored.config == model.config


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(), reason="BF16 CUDA")
@torch.no_grad()
def test_mixed_precision_score_drift():
    """Compare shared tiled accumulation with explicit branches at BF16 precision."""
    torch.manual_seed(19)
    model = LoopVLForConditionalGeneration(AutoConfig.for_model("loopvl", round_rotary_to_bfloat16=True))
    model.eval().cuda()
    model.vision_encoder.bfloat16()
    model.language_model.bfloat16()
    core = model.language_model.model
    core.visual_anchor.float()
    core.visual_gate.float()
    core.visual_gate.out_proj.weight.normal_(std=0.2)
    processor = LoopVLProcessor(model.config)
    batch = processor([[12, 3], [2, 17]], images=[[torch.randn(3, 8, 12)], []], device="cuda")
    ids = torch.randint(3, 100, (2, 3, 4), device="cuda")
    # Record each error directly. The general harness retains its strict
    # FP32 defaults. Only this BF16 workload uses a precision-specific bound.
    report = MultimodalHarness(model).verify(batch, ids)
    print("Explicit and shared maximum token errors", report.max_log_prob_error, report.max_shared_log_prob_error)
    assert report.same_winners
    assert report.max_log_prob_error < 0.0625
    assert report.max_shared_log_prob_error < 0.0625


def test_published_language_override_and_preset():
    from dataclasses import asdict
    from coai import HrmTextConfig, LoopVLConfig

    cfg = LoopVLConfig.released()
    assert cfg.text_config.L_bp_cycles == (3, 3)
    text = HrmTextConfig.released().to_dict()
    text.pop("L_bp_cycles")
    vision = dict(asdict(cfg.vision_config), model_type="penguinvl_vision_encoder")
    recurrent = dict(rope_mode="hybrid_2d", use_visual_gate=True, use_visual_anchor=True,
                     gate_dim=cfg.gate_dim, anchor_raw_init=cfg.anchor_raw_init,
                     anchor_max_scale=cfg.anchor_max_scale)
    language = dict(max_position_embeddings=8192, rope_parameters=cfg.text_config.rope_parameters)
    external = dict(model_type="loopvl", format_version=1, text_config=text, vision_config=vision,
                    loopvl_config=dict(language=language, recurrent_visual=recurrent))
    assert LoopVLConfig.from_dict(external) == cfg
    language["L_cycles"] = 4
    with pytest.raises(ValueError, match="Inconsistent"):
        LoopVLConfig.from_dict(external)


def test_reject_ambiguous_layouts():
    model, processor = pair()
    with pytest.raises(ValueError):
        processor([[1]], images=[[torch.randn(3, 5, 8)]])
    with pytest.raises(ValueError):
        processor([[model.config.image_token_id]])
    batch = processor([[1, 2, 3]], images=[[torch.randn(3, 4, 8)]])
    batch["input_ids"][0, 0] = 22
    with pytest.raises(ValueError, match="grid"):
        model.prefill(**batch)
    with pytest.raises(ValueError, match="prefix"):
        model.prefill(torch.tensor([[1, 2, 3]]), token_type_ids=torch.tensor([[0, 1, 0]]))
    with pytest.raises(ValueError, match="text continuation"):
        prompt = processor([[1, 2]])
        cache = model.prefill(**prompt)[1]
        model.inspect(**prompt, past_key_values=cache)
