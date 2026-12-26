"""Tiny offline comparisons against the complete Transformers 4.57.3 image-text model.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mistral3/modeling_mistral3.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/modeling_pixtral.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/pixtral/processing_pixtral.py
"""

import pytest
import torch

from coai.models.vision_language.mistral3 import Mistral3Config, Mistral3ForImageTextToText, Mistral3Processor


@pytest.fixture
def hf(monkeypatch):
    module = pytest.importorskip("transformers")
    if module.__version__ != "4.57.3":
        pytest.skip("Requires Transformers 4.57.3")
    for name in ("_librosa_available", "_torchvision_available"):
        monkeypatch.setattr(module.utils.import_utils, name, False)
    return module


def pair(hf, backend="eager", **options):
    # The released decoder's Q width differs from the residual width.
    reference = hf.Mistral3Config(
        vision_config=dict(model_type="pixtral", hidden_size=32, intermediate_size=56, num_hidden_layers=2,
                           num_attention_heads=4, image_size=32, patch_size=4, hidden_act="silu"),
        text_config=dict(model_type="mistral", vocab_size=96, hidden_size=48, intermediate_size=80,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         sliding_window=None, rope_theta=1e9, rms_norm_eps=1e-5, tie_word_embeddings=False),
        **options,
    )
    reference._attn_implementation = backend
    upstream = hf.AutoModelForImageTextToText.from_config(reference).eval()
    cfg = Mistral3Config.from_dict(dict(reference.to_dict(), attention_backend=backend))
    local = Mistral3ForImageTextToText(cfg).eval()
    local.load_state_dict(upstream.state_dict(), strict=True)
    assert local.embedding.weight is not local.lm_head.weight
    return local, upstream


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-6)


def test_packed_vision_fusion_and_backward(hf):
    local, ref = pair(hf)
    sizes = torch.tensor([[16, 24], [8, 16], [24, 8]])
    pixels = torch.randn(3, 3, 24, 24, requires_grad=True)
    source = pixels.detach().clone().requires_grad_()
    options = dict(image_sizes=sizes, output_hidden_states=True, output_attentions=True)
    vision = local.vision_tower(pixels, **options)
    expected_vision = ref.vision_tower(source, **options)
    assert len(vision.hidden_states) == 3 and len(vision.attentions) == 2
    for a, b in zip(vision.hidden_states + vision.attentions,
                    expected_vision.hidden_states + expected_vision.attentions, strict=True):
        close(a, b)

    # Delimiters occupy decoder positions. Only the eleven IMG embeddings are replaced.
    ids = torch.tensor([
        [1, 10, 10, 10, 12, 10, 10, 10, 13, 8, 10, 10, 13, 7, 3, 4],
        [1, 9, 10, 12, 10, 12, 10, 13, 5, 6, 7, 8, 9, 4, 3, 2],
    ])
    labels = ids.clone()
    labels[:, :-3] = -100
    args = dict(input_ids=ids, image_sizes=sizes, labels=labels, use_cache=True, output_hidden_states=True,
                output_attentions=True)
    expected = ref(pixel_values=source, **args)
    actual = local.inspect(pixel_values=pixels, **args)
    assert actual.image_hidden_states.shape == (11, 48)
    close(actual.image_hidden_states, expected.image_hidden_states)
    close(actual.logits, expected.logits)
    close(actual.loss, expected.loss)
    for a, b in zip(actual.hidden_states + actual.attentions,
                    expected.hidden_states + expected.attentions, strict=True):
        close(a, b)
    for i, layer in enumerate(actual.past_key_values.kv.layers):
        for name, tensor in zip(("key", "value"), expected.past_key_values[i], strict=True):
            close(layer[name], tensor)

    loss = local.loss(ids, labels, pixel_values=pixels, image_sizes=sizes)
    close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    assert pixels.grad.abs().sum() > 0
    close(pixels.grad, source.grad)
    target = dict(ref.named_parameters())
    for name, param in local.named_parameters():
        assert param.grad is not None and target[name].grad is not None, name
        close(param.grad, target[name].grad)
    assert local.vision_tower.patch_conv.weight.grad.abs().sum() > 0
    assert local.multi_modal_projector.patch_merger.merging_layer.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("side,backend", [("left", "sdpa"), ("right", "eager")])
@torch.no_grad()
def test_padded_prefill_and_cached_suffix(hf, side, backend):
    local, ref = pair(hf, backend)
    batch = Mistral3Processor(local.config, padding_side=side)([
        [[1], torch.randn(3, 16, 24), [7, 9]],
        [[1], torch.randn(3, 8, 16), [4]],
        [[1, 4, 7]],
    ])
    mask = batch["attention_mask"]
    width = mask.size(1)
    positions = (mask.long().cumsum(1) - 1).masked_fill(~mask, 1)
    slots = torch.arange(width)
    expected = ref(**batch, position_ids=positions, cache_position=slots, use_cache=True)
    actual = local.inspect(**batch, cache_position=slots, use_cache=True)
    close(actual.logits[mask], expected.logits[mask])
    close(actual.position_ids, positions)
    first, cache = local.prefill(**batch)
    last = torch.arange(width).masked_fill(~mask, -1).amax(1)
    close(first, expected.logits[torch.arange(3), last])
    assert cache.length == width
    close(cache.next_position, mask.sum(1))
    for suffix in (torch.tensor([[17, 8], [23, 9], [19, 6]]), torch.tensor([[2], [5], [7]])):
        steps = torch.arange(suffix.size(1))
        positions = mask.sum(1)[:, None] + steps
        slots = mask.size(1) + steps
        mask = torch.cat((mask, torch.ones_like(suffix, dtype=torch.bool)), 1)
        expected = ref(input_ids=suffix, past_key_values=expected.past_key_values, attention_mask=mask,
                       position_ids=positions, cache_position=slots, use_cache=True)
        logits, cache = local.decode(suffix, cache, attention_mask=mask, cache_position=slots)
        close(logits, expected.logits)
        close(cache.next_position, mask.sum(1))
        for i, layer in enumerate(cache.kv.layers):
            for name, tensor in zip(("key", "value"), expected.past_key_values[i], strict=True):
                close(layer[name].transpose(1, 2)[mask], tensor.transpose(1, 2)[mask])


@torch.no_grad()
def test_greedy_generation_with_media_suppression(hf):
    local, ref = pair(hf, "sdpa")
    batch = Mistral3Processor(local.config)([
        [[1], torch.randn(3, 16, 24), [4]], [[1, 6], torch.randn(3, 24, 8), [7, 8]],
    ])
    expected = ref.generate(**batch, max_new_tokens=5, do_sample=False, suppress_tokens=list(local.config.media_ids),
                            pad_token_id=local.config.pad_token_id, eos_token_id=None)
    actual = local.generate(**batch, max_new_tokens=5, eos_token_id=[])
    assert torch.equal(actual, expected)


@torch.no_grad()
def test_intermediate_vision_layer_and_projection(hf):
    local, ref = pair(hf, vision_feature_layer=-2, multimodal_projector_bias=True, spatial_merge_size=1)
    sizes = torch.tensor([[8, 12], [16, 8]])
    images = torch.randn(2, 3, 16, 12)
    actual = local.get_image_features(images, sizes)
    assert [len(x) for x in actual] == [6, 8]
    for a, b in zip(actual, ref.get_image_features(images, sizes), strict=True):
        close(a, b)
    batch = Mistral3Processor(local.config)([[[1], images[0, :, :8], [7]]])
    close(local(**batch, vision_feature_layer=-1), ref(**batch, vision_feature_layer=-1).logits)


@torch.no_grad()
def test_sharded_interchange(hf, tmp_path):
    local, ref = pair(hf)
    batch = Mistral3Processor(local.config)([[[1], torch.randn(3, 16, 24), [20]]])
    logits = ref(**batch, use_cache=False).logits
    ref.save_pretrained(tmp_path / "hf", safe_serialization=True, max_shard_size="100KB")
    loaded = Mistral3ForImageTextToText.from_pretrained(tmp_path / "hf")
    close(loaded(**batch), logits)
    local.save_safetensors(tmp_path / "coai", max_shard_bytes=100000)
    restored = hf.AutoModelForImageTextToText.from_pretrained(
        tmp_path / "coai", local_files_only=True, attn_implementation="eager",
    )
    close(restored(**batch, use_cache=False).logits, logits)

    tied = Mistral3ForImageTextToText(Mistral3Config(tie_word_embeddings=True))
    tied.save_safetensors(tmp_path / "tied")
    restored = Mistral3ForImageTextToText.from_pretrained(tmp_path / "tied")
    assert restored.embedding.weight is restored.lm_head.weight
    close(restored(**batch), tied(**batch))


def test_pixtral_rgb_resize_and_expansion(hf):
    pytest.importorskip("PIL")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    cfg = Mistral3Config()
    vocabulary = {f"t{i}": i for i in range(32)}
    controls = ["[IMG]", "[IMG_BREAK]", "[IMG_END]"]
    for i, token in zip((10, 12, 13), controls):
        vocabulary[token] = vocabulary.pop(f"t{i}")
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="t3")),
        additional_special_tokens=controls, pad_token="t0", padding_side="left",
    )
    processor = hf.PixtralProcessor(
        image_processor=hf.PixtralImageProcessor(size={"longest_edge": 32}), tokenizer=tokenizer,
        patch_size=4, spatial_merge_size=2,
    )
    a = torch.randint(256, (3, 13, 21), dtype=torch.uint8)
    b = torch.randint(256, (3, 49, 21), dtype=torch.uint8)
    expected = processor(images=[a, b], text=["t1[IMG]t4", "t1[IMG]t7"], padding=True, return_tensors="pt")
    actual = Mistral3Processor(cfg)([[[1], a, [4]], [[1], b, [7]]])
    for key, value in actual.items():
        close(value, expected[key].to(value.dtype))
