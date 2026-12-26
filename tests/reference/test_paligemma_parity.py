"""Match Transformers PaliGemma tensors without external model downloads.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/paligemma
"""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText, PaliGemmaProcessor

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Requires Transformers 4.57.3", allow_module_level=True)


def setup_pair(kind, tied=True):
    torch.manual_seed(720)
    config = AutoConfig.for_model(
        "paligemma", text_config=dict(model_type=kind, query_pre_attn_scalar=32 if kind == "gemma2" else 16),
        attention_backend="eager", tie_word_embeddings=tied, image_token_index=128,
    )
    external = hf.PaliGemmaConfig.from_dict(config.to_transformers_dict())
    external._attn_implementation = "eager"
    ref = hf.PaliGemmaForConditionalGeneration(external).eval()
    model = AutoModelForImageTextToText.from_config(config).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    return model, ref, PaliGemmaProcessor(config)


@pytest.mark.parametrize("kind", ["gemma", "gemma2"])
def test_reference_features_prefix_causal_answers_and_gradients(kind):
    model, ref, processor = setup_pair(kind)
    images = torch.randn(2, 3, 16, 16)
    queries = [[5, 6], [8, 9]]
    prompt = processor(queries, images)
    states = model.model.inspect(**prompt, use_cache=True)
    upstream = ref(**prompt, use_cache=True)
    torch.testing.assert_close(states.image_hidden_states, upstream.image_hidden_states, atol=2e-6, rtol=2e-5)
    logits = model.lm_head(states.last_hidden_state)
    torch.testing.assert_close(logits, upstream.logits, atol=4e-6, rtol=2e-5)
    for layer, snapshot in enumerate(states.past_key_values.kv.layers):
        for key, tensor in zip(("key", "value"), upstream.past_key_values[layer], strict=True):
            torch.testing.assert_close(snapshot[key], tensor, atol=5e-6, rtol=3e-5)
    batch = processor(queries, images, answers=[[7, 4, 5], [9, 3, 1]])
    expected = ref(**batch, use_cache=False)
    dense = model(**{k: v for k, v in batch.items() if k != "labels"})
    loss = model.loss(**batch)
    torch.testing.assert_close(dense, expected.logits, atol=4e-6, rtol=2e-5)
    torch.testing.assert_close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    other = dict(ref.named_parameters())
    errors = []
    for name, weight in model.named_parameters():
        assert weight.grad is not None and other[name].grad is not None, name
        torch.testing.assert_close(weight.grad, other[name].grad, atol=2e-5, rtol=3e-4, msg=name)
        errors.append((weight.grad - other[name].grad).abs().max().item())
    print(kind, "max logit and gradient errors", float((dense - expected.logits).abs().max().detach()), max(errors))


@pytest.mark.parametrize("kind,tied", [("gemma", True), ("gemma2", False)])
def test_external_sharded_weights_both_directions(tmp_path, kind, tied):
    pytest.importorskip("safetensors")
    model, ref, processor = setup_pair(kind, tied)
    prompt = processor([[8, 5]], [torch.randn(3, 16, 16)])
    ref.save_pretrained(tmp_path / "original", safe_serialization=True, max_shard_size="150KB")
    loaded = AutoModelForImageTextToText.from_pretrained(tmp_path / "original")
    torch.testing.assert_close(model(**prompt), loaded(**prompt))
    model.save_safetensors(tmp_path / "export", max_shard_bytes=170000)
    imported = hf.PaliGemmaForConditionalGeneration.from_pretrained(
        tmp_path / "export", local_files_only=True, attn_implementation="eager",
    ).eval()
    torch.testing.assert_close(model(**prompt), imported(**prompt).logits, rtol=3e-5, atol=4e-6)
