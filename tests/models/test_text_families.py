"""Independent input, task, training, cache and checkpoint contracts for text families."""

import pytest
import torch
from torch.nn import functional as F

from coai import (
    AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForMaskedLM,
    AutoModelForSeq2SeqLM, AutoModelForSequenceClassification,
    AutoModelForTokenClassification, BertConfig, GPT2Config, T5Config,
)
from coai.harness import DecoderBackend, TeacherForcingBackend
from coai.harness.__main__ import load_config


COMMON = dict(vocab_size=23, dim=16, heads=4, hidden_dim=24, dropout=0.0)
GPT = GPT2Config(**COMMON, max_positions=16, layers=2)
BERT = BertConfig(**COMMON, layers=2, num_labels=4, max_positions=16)
T5 = T5Config(**COMMON, encoder_layers=1, decoder_layers=2, eos_token_id=None)


@pytest.mark.parametrize("config,factory,channels", [
    (GPT, AutoModel, 16), (GPT, AutoModelForCausalLM, 23),
    (BERT, AutoModel, 16), (BERT, AutoModelForMaskedLM, 23),
    (BERT, AutoModelForSequenceClassification, 4), (BERT, AutoModelForTokenClassification, 4),
    (T5, AutoModel, 16), (T5, AutoModelForSeq2SeqLM, 23),
])
def test_auto_family_round_trip_and_backward(config, factory, channels, tmp_path):
    model = factory.from_config(config)
    ids = torch.randint(23, (2, 9))
    arguments = (ids, ids[:, :5]) if config is T5 else (ids,)
    logits = model(*arguments)
    if factory is AutoModelForSequenceClassification:
        assert logits.shape == (2, channels)
    else:
        assert logits.shape == (2, 5 if config is T5 else 9, channels)
    logits.square().mean().backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.isfinite().all(), name
    model.save_pretrained(tmp_path)
    assert AutoConfig.from_pretrained(tmp_path) == config
    restored = factory.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(*arguments), logits, rtol=0, atol=0)


def test_gpt_position_offset_branch_and_harness(tmp_path):
    model = AutoModelForCausalLM.from_config(GPT).eval()
    assert model.output.weight is model.embedding.weight
    ids = torch.randint(23, (2, 13))
    expected = model(ids)
    prefix, cache = model.decode(ids[:, :6])
    torch.testing.assert_close(prefix, expected[:, :6])
    rows = torch.tensor([1, 0, 1])
    suffix, _ = model.decode(ids[rows, 6:], cache.select(rows))
    torch.testing.assert_close(suffix, expected[rows, 6:])
    with pytest.raises(ValueError, match="position"):
        model.decode(ids, cache)
    with pytest.raises(ValueError, match="cache"):
        AutoModelForCausalLM.from_config(GPT).decode(ids[:, :1], cache)
    model.save_pretrained(tmp_path)
    assert load_config(tmp_path / "config.json") == GPT
    prompt, choices = (3, 1, 7), ((5,), (4, 9, 10))
    assert DecoderBackend(model).scores(prompt, choices) == pytest.approx(
        TeacherForcingBackend(model).scores(prompt, choices), abs=1e-5,
    )
    torch.testing.assert_close(model.generate(ids[:, :6], 4), model.generate(ids[:, :6], 4, use_cache=False))


def test_bert_sees_future_tokens_but_not_padding():
    model = AutoModelForMaskedLM.from_config(BERT)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    mask = torch.tensor([[True, True, True, False, False]])
    expected = model(ids, mask)
    torch.testing.assert_close(expected[:, :3], model(ids[:, :3]))
    changed = ids.clone()
    changed[0, 2] = 8
    assert not torch.equal(model(changed, mask)[:, 0], expected[:, 0])
    categories = torch.tensor([[0, 0, 1, 1, 1]])
    assert not torch.equal(model(ids, mask, categories), expected)
    labels = torch.tensor([[-100, 7, -100, 10, 11]])
    torch.testing.assert_close(model.loss(ids, labels, mask), F.cross_entropy(expected[:, 1], labels[:, 1]))
    assert model.loss(ids, torch.full_like(ids, -100)).item() == 0


def test_t5_shift_padding_target_causality_and_one_source_pass():
    model = AutoModelForSeq2SeqLM.from_config(T5).eval()
    source = torch.tensor([[2, 3, 4, 5, 6]])
    valid = torch.tensor([[True, True, True, False, False]])
    labels = torch.tensor([[7, 8, 9, -100, -100]])
    decoder = model.shift_right(labels)
    assert decoder.tolist() == [[0, 7, 8, 9, 0]]
    logits = model(source, decoder, valid)
    torch.testing.assert_close(logits[:, :3], model(source[:, :3], decoder[:, :3]))
    expected = F.cross_entropy(logits[0, :3], labels[0, :3])
    torch.testing.assert_close(model.loss(source, labels, valid), expected)
    calls = []
    handle = model.encoder[0].register_forward_hook(lambda *args: calls.append(1))
    output = model.generate(source, 4, attention_mask=valid)
    handle.remove()
    assert calls == [1] and output.shape == (1, 4)
    torch.testing.assert_close(output[:, 0], logits[:, 0].argmax(-1))


def test_factories_reject_wrong_tasks():
    with pytest.raises(ValueError):
        AutoModelForCausalLM.from_config(BERT)
    with pytest.raises(ValueError):
        AutoModelForSeq2SeqLM.from_config(GPT)
    with pytest.raises(ValueError):
        AutoModelForMaskedLM.from_config(T5)
