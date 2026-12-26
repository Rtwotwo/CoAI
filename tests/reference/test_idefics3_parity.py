"""Offline CPU comparison with the pinned Idefics3 implementation.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/idefics3/modeling_idefics3.py
"""

import pytest
import torch

from coai.models.vision_language.idefics3 import Idefics3Config, Idefics3ForConditionalGeneration


def test_interleaved_reference(monkeypatch, tmp_path):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "4.57.3":
        pytest.skip("Requires Transformers 4.57.3")
    for name in ("_librosa_available", "_torchvision_available"):
        monkeypatch.setattr(hf.utils.import_utils, name, False)
    torch.manual_seed(839)
    cfg = Idefics3Config(attention_backend="eager", text_config=dict(num_key_value_heads=2))
    external = hf.Idefics3Config.from_dict(cfg.to_transformers_dict())
    external._attn_implementation = "eager"
    ref = hf.Idefics3ForConditionalGeneration(external).eval()
    model = Idefics3ForConditionalGeneration(cfg).eval()
    model.load_state_dict(ref.state_dict(), strict=True)

    pixels = torch.randn(2, 2, 3, 16, 16)
    pixels[1, 0].zero_()
    mask = torch.ones(2, 2, 16, 16, dtype=torch.long)
    mask[0, 1, 9:] = 0
    mask[1, 1, :, 8:] = 0
    block = [cfg.image_token_id] * 4
    ids = torch.tensor([[1, *block, 4, *block, 5, 6], [1, 7, *block, 8, 9, 10, 11, 4, 2]])
    prompt = dict(input_ids=ids, pixel_values=pixels, pixel_attention_mask=mask)
    labels = ids.clone()
    labels[:, :-2] = -100
    expected = ref(**prompt, labels=labels, use_cache=True)
    actual = model.model.inspect(**prompt, use_cache=True)

    def compare(x, y):
        torch.testing.assert_close(x, y, rtol=2e-5, atol=3e-6)

    compare(actual.image_hidden_states, expected.image_hidden_states)
    compare(model.lm_head(actual.last_hidden_state), expected.logits)
    for i, layer in enumerate(actual.past_key_values.kv.layers):
        for name, target in zip(("key", "value"), expected.past_key_values[i], strict=True):
            compare(layer[name], target)
    suffix = torch.tensor([[12, 13], [14, 15]])
    got, _ = model.decode(suffix, actual.past_key_values)
    compare(got, ref(input_ids=suffix, past_key_values=expected.past_key_values, use_cache=True).logits)
    loss = model.loss(**prompt, labels=labels)
    compare(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    params = dict(ref.named_parameters())
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        compare(param.grad, params[name].grad)

    ref.save_pretrained(tmp_path / "upstream", safe_serialization=True, max_shard_size="200KB")
    loaded = Idefics3ForConditionalGeneration.from_pretrained(tmp_path / "upstream")
    compare(loaded(**prompt), expected.logits)
    model.save_safetensors(tmp_path / "native", max_shard_bytes=200000)
    restored = hf.Idefics3ForConditionalGeneration.from_pretrained(
        tmp_path / "native", local_files_only=True, attn_implementation="eager",
    )
    compare(restored(**prompt, use_cache=False).logits, expected.logits)
