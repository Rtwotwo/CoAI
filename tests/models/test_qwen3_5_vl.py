"""Dense Qwen3.5 vision-language integration and local checkpoint regression.

Reference https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json
"""

import copy

import pytest
import torch
from torch.nn import functional as F

from coai import (
    AutoConfig, AutoModel, AutoModelForImageTextToText,
    Qwen3_5Config, Qwen3_5ForConditionalGeneration, Qwen3_5Model, Qwen3_5Processor,
)
from coai.harness import MultimodalHarness
from coai.models.vision_language.qwen3_5_vl import Video, partial_mrope
from coai.optim import build_optimizer


def make_pair(**options):
    torch.manual_seed(115)
    cfg = AutoConfig.for_model("qwen3_5", **options)
    model = AutoModelForImageTextToText.from_config(cfg)
    assert isinstance(model, Qwen3_5ForConditionalGeneration)
    return model, Qwen3_5Processor(cfg)


def rows():
    return [
        [[5], torch.randn(3, 16, 24), [12, 14]],
        [[4], Video(torch.rand(3, 3, 8, 16), [[3], [9, 7]]), [13]],
        [[6, 8, 11]],
    ]


def test_auto_roundtrip_and_published_schema():
    cfg = Qwen3_5Config.released()
    assert cfg.text_config.rotary_width == 64 and cfg.mrope_section == (11, 11, 10)
    assert cfg == Qwen3_5Config.from_dict(cfg.to_dict())
    upstream = cfg.to_transformers_dict()
    assert isinstance(upstream["text_config"]["layer_types"], list)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(Qwen3_5Config.from_dict(upstream))
    assert sum(p.numel() for p in model.parameters()) == 873438784
    assert len(model.state_dict()) == 489
    assert sum(k.startswith("mtp.") for k in model.state_dict()) == 15
    assert model.lm_head.weight is model.embedding.weight
    assert isinstance(AutoModel.from_config(Qwen3_5Config()), Qwen3_5Model)


@pytest.mark.parametrize("tie", [True, False])
@pytest.mark.parametrize("archive", ["native", "safetensors"])
def test_save_load(tmp_path, archive, tie):
    model, process = make_pair(mtp_num_hidden_layers=1, tie_word_embeddings=tie)
    batch = process(rows(), return_mm_token_type_ids=True)
    model.eval()
    if archive == "native":
        model.save_pretrained(tmp_path)
    else:
        pytest.importorskip("safetensors")
        model.save_safetensors(tmp_path, max_shard_bytes=40000)
        assert (tmp_path / "model.safetensors.index.json").is_file()
    loaded = AutoModelForImageTextToText.from_pretrained(tmp_path)
    assert loaded.config == model.config
    assert loaded.lm_head.weight.is_meta is False
    assert (loaded.lm_head.weight is loaded.embedding.weight) == tie
    assert not any(t.is_meta for t in loaded.buffers())
    torch.testing.assert_close(model(**batch), loaded(**batch), rtol=0., atol=0.)
    torch.testing.assert_close(model.mtp.fc.weight, loaded.mtp.fc.weight)


def test_tied_projection_and_draft_loading_are_strict():
    model, _ = make_pair(mtp_num_hidden_layers=1)
    state = model.state_dict()
    state["lm_head.weight"] = state["lm_head.weight"] + .001
    with pytest.raises(ValueError, match="disagree"):
        model.from_state_dict(model.config, state)
    del state["lm_head.weight"], state["mtp.fc.weight"]
    with pytest.raises(RuntimeError, match="mtp.fc.weight"):
        model.from_state_dict(model.config, state)


def test_rotary_axes_and_unrotated_tail():
    cfg = Qwen3_5Config()
    positions = torch.tensor([[[1, 2]], [[6, 7]], [[8, 9]]])
    cos, sin = partial_mrope(positions, cfg, torch.float32)
    angles = torch.tensor([[1., 6., 8., 1.], [2., 7., 9., 2.]])
    angles *= cfg.text_config.rope_theta ** (-torch.arange(4).float() / 4)
    assert cos.shape == (1, 1, 2, 8)
    torch.testing.assert_close(cos[0, 0], angles.cos().repeat(1, 2))
    torch.testing.assert_close(sin[0, 0], angles.sin().repeat(1, 2))


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_teacher_forced_choices_and_padded_suffix(backend):
    model, process = make_pair(attention_backend=backend)
    prompt = process(rows(), return_mm_token_type_ids=True)
    answers = torch.randint(1, 24, (3, 2, 4))
    report = MultimodalHarness(model).verify(prompt, answers)
    assert report.passed
    assert model.training
    model.eval()
    logits, cache = model.prefill(**prompt)
    details = model.model.inspect(**prompt, output_hidden_states=True, output_attentions=True)
    assert len(details.hidden_states) == 5 and len(details.attentions) == 4
    assert all(x is None for x in details.attentions[:3])
    assert details.attentions[3] is not None
    torch.testing.assert_close(logits, model.lm_head(details.last_hidden_state[:, -1]))
    mask = torch.tensor([[1, 1], [1, 0], [0, 0]])
    full = torch.cat((prompt["attention_mask"], mask), 1)
    a, prefix = model.decode(answers[:, 0, :2], cache, attention_mask=mask)
    b, other = model.decode(answers[:, 0, :2], cache, attention_mask=full)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(prefix.next_position, cache.next_position + mask.sum(1))
    torch.testing.assert_close(prefix.kv.layers, other.kv.layers)


def test_draft_alignment_and_language_loss_are_shifted_once():
    model, process = make_pair(mtp_num_hidden_layers=1)
    batch = process([[[2, 3, 4]]], answers=[[7, 9, 8]])
    labels = batch.pop("labels")
    result = model.training_loss(**batch, labels=labels, mtp_weight=.23, token_chunk_size=2, vocab_chunk_size=17)
    assert result.language_targets == result.draft_targets == 3
    out = model.model.inspect(**batch)
    states = out.last_hidden_state
    expected = F.cross_entropy(model.lm_head(states)[0, :-1], labels[0, 1:])
    draft = model.mtp(
        states[:, :-2], model.embedding(batch["input_ids"][:, 1:-1]),
        partial_mrope(out.position_ids[:, :, :-2], model.config, states.dtype),
    )
    auxiliary = F.cross_entropy(model.lm_head(draft)[0], labels[0, 2:])
    torch.testing.assert_close(result.language_loss, expected)
    torch.testing.assert_close(result.draft_loss, auxiliary)
    torch.testing.assert_close(result.loss, expected + .23 * auxiliary)
    result.loss.backward()
    assert model.mtp.fc.weight.grad.norm() > 0


def test_checkpointed_training_updates_all_towers_and_respects_masking():
    model, process = make_pair(mtp_num_hidden_layers=1, gradient_checkpointing=True)
    data = process(rows(), answers=[[2, 6, 7], [9, 3], [2, 7]])
    opt = build_optimizer(model, module_lrs={"model.visual": 1e-5, "model.visual.merger": .0003, "mtp": .0002})
    result = model.training_loss(**data, mtp_weight=.15)
    assert result.language_targets == 7
    result.loss.backward()
    for component in [model.model.visual, model.model.language_model, model.mtp]:
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in component.parameters())
    opt.step()
    with pytest.raises(ValueError, match="cache-free"):
        model.model.inspect(data["input_ids"], **{k: v for k, v in data.items()
                            if k not in ("labels", "input_ids")}, use_cache=True)


def test_all_ignored_is_connected_and_no_accidental_drafting():
    model, process = make_pair()
    batch = process([[[1]]])
    value = model.loss(**batch, labels=torch.full_like(batch["input_ids"], -100))
    assert value.item() == 0.
    value.backward()
    with pytest.raises(ValueError, match="MTP"):
        model.loss(**batch, mtp_weight=.1)


def test_cache_revision_modality_validation_and_mode_restoration():
    model, process = make_pair()
    model.train()
    model.model.visual.eval()
    prompt = process(rows(), return_mm_token_type_ids=True)
    generated = model.generate(**prompt, max_new_tokens=3)
    assert model.training and not model.model.visual.training
    assert not torch.isin(generated[:, -3:], torch.tensor(model.config.media_ids)).any()
    model.eval()
    _, cache = model.prefill(**prompt)
    with pytest.raises(ValueError, match="mm_token_type_ids"):
        model(**dict(prompt, mm_token_type_ids=torch.zeros_like(prompt["input_ids"])))
    ids = torch.full((3, 1), 1)
    with pytest.raises(ValueError, match="media"):
        model.decode(ids.fill_(model.config.image_token_id), cache)
    with torch.no_grad():
        model.embedding.weight.add_(.1)
    with pytest.raises(ValueError, match="stale"):
        model.decode(ids.fill_(1), cache)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_training_with_mixed_padding_and_shared_embeddings():
    model, process = make_pair(mtp_num_hidden_layers=1)
    data = process(rows(), answers=[[4, 6, 8], [5, 9], [8, 7, 3]], device="cuda")
    model.cuda()
    expected = copy.deepcopy(model)
    a = model.loss(**data, mtp_weight=.2)
    b = expected.loss(**data, mtp_weight=.2, token_chunk_size=4, vocab_chunk_size=32)
    torch.testing.assert_close(a, b)
    a.backward()
    b.backward()
    for left, right in zip(model.parameters(), expected.parameters()):
        torch.testing.assert_close(left.grad, right.grad, atol=3e-5, rtol=3e-4)
