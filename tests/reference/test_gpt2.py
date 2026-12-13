"""Compare local GPT-2 execution with the pinned offline Transformers implementation."""

import pytest
import torch

import coai
from coai.checkpoint_utils import inspect_checkpoint

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Use the pinned reference extra", allow_module_level=True)


def configuration(**options):
    """Use an asymmetric MLP so a silent transposition cannot pass by shape."""
    cfg = hf.GPT2Config(
        vocab_size=47, n_positions=32, n_embd=24, n_inner=51, n_layer=2, n_head=4,
        resid_pdrop=0., embd_pdrop=0., attn_pdrop=0., pad_token_id=0, **options,
    )
    cfg._attn_implementation = "eager"
    return cfg


def gradients(model, reference):
    actual = dict(model.named_parameters())
    expected = dict(reference.named_parameters())
    assert actual.keys() == expected.keys()
    errors = []
    for name, param in actual.items():
        target = expected[name].grad
        torch.testing.assert_close(param.grad, target, atol=3e-6, rtol=3e-4, msg=name)
        if target is not None:
            errors.append((param.grad - target).abs().max().item())
    return max(errors)


@pytest.mark.parametrize("options", [
    {},
    dict(tie_word_embeddings=False, scale_attn_weights=False, activation_function="relu"),
    dict(reorder_and_upcast_attn=True, scale_attn_by_inverse_layer_idx=True),
    dict(add_cross_attention=True),
])
def test_gpt2_import_backward_and_export(options, tmp_path):
    torch.manual_seed(1907)
    upstream = hf.GPT2LMHeadModel(configuration(**options)).eval()
    source = tmp_path / "upstream"
    upstream.save_pretrained(source, max_shard_size="6KB")
    assert inspect_checkpoint(source, coai.GPT2ForCausalLM).compatible
    model = coai.AutoModelForCausalLM.from_pretrained(source)
    assert model.state_dict().keys() == upstream.state_dict().keys()
    ids = torch.randint(1, 47, (2, 10))
    mask = torch.ones_like(ids)
    mask[0, -2:] = 0
    labels = ids.masked_fill(~mask.bool(), -100)
    inputs = dict(attention_mask=mask, token_type_ids=ids % 2, position_ids=torch.arange(2, 12)[None])
    if options.get("add_cross_attention"):
        inputs.update(
            encoder_hidden_states=torch.randn(2, 5, 24),
            encoder_attention_mask=torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]),
        )
    flags = dict(output_attentions=True, output_hidden_states=True, use_cache=False, labels=labels)
    expected = upstream(ids, **inputs, **flags)
    actual = model.inspect(ids, **inputs, **flags)
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual.loss, expected.loss)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    torch.testing.assert_close(actual.attentions, expected.attentions)
    if options.get("add_cross_attention"):
        torch.testing.assert_close(actual.cross_attentions, expected.cross_attentions)
    actual.loss.backward()
    expected.loss.backward()
    error = gradients(model, upstream)
    print(f"GPT2 max logits {(actual.logits - expected.logits).detach().abs().max():.3g}, gradients {error:.3g}")
    exported = tmp_path / "coai"
    model.save_safetensors(exported, max_shard_bytes=8192)
    restored = hf.AutoModelForCausalLM.from_pretrained(exported, local_files_only=True, attn_implementation="eager")
    torch.testing.assert_close(restored(ids, **inputs, use_cache=False).logits, expected.logits)


@pytest.mark.parametrize("name, factory", [
    ("GPT2Model", coai.AutoModel),
    ("GPT2ForSequenceClassification", coai.AutoModelForSequenceClassification),
    ("GPT2ForTokenClassification", coai.AutoModelForTokenClassification),
    ("GPT2ForQuestionAnswering", coai.AutoModelForQuestionAnswering),
    ("GPT2DoubleHeadsModel", coai.AutoModelForMultipleChoice),
])
def test_gpt2_task_heads(tmp_path, name, factory):
    torch.manual_seed(23)
    cls = getattr(hf, name)
    upstream = cls(configuration(num_labels=3)).eval()
    upstream.save_pretrained(tmp_path)
    model = factory.from_pretrained(tmp_path)
    assert set(model.state_dict()) == set(upstream.state_dict())
    ids = torch.randint(1, 47, (2, 8))
    args = {}
    if name == "GPT2DoubleHeadsModel":
        ids = ids.reshape(2, 2, 4)
        args["mc_token_ids"] = torch.tensor([[2, 3], [3, 1]])
    expected = upstream(ids, **args)
    actual = model(ids, **args)
    if name == "GPT2DoubleHeadsModel":
        torch.testing.assert_close(actual.mc_logits, expected.mc_logits)
        torch.testing.assert_close(actual.logits, expected.logits)
    elif name == "GPT2ForQuestionAnswering":
        torch.testing.assert_close(actual.start_logits, expected.start_logits)
        torch.testing.assert_close(actual.end_logits, expected.end_logits)
    elif name == "GPT2Model":
        torch.testing.assert_close(actual, expected.last_hidden_state)
    else:
        torch.testing.assert_close(actual, expected.logits)
