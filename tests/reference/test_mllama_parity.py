"""Compare Llama 3.2 Vision against Transformers 4.57.3 entirely offline.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mllama/modeling_mllama.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/cache_utils.py
"""

import json

import pytest
import torch

from coai import AutoModelForImageTextToText, MllamaConfig, MllamaForConditionalGeneration, MllamaProcessor
from coai.inference import MllamaImageCache

hf = pytest.importorskip("transformers")
if hf.__version__ != "4.57.3":
    pytest.skip("Requires Transformers 4.57.3", allow_module_level=True)


@pytest.fixture
def pair():
    torch.manual_seed(324)
    # The 4.57.3 rotary embedding reads rope_type even for unscaled RoPE.
    config = MllamaConfig(
        attention_backend="eager", compact_memory=False, text_config={"rope_scaling": {"rope_type": "default"}},
    )
    external = hf.MllamaConfig.from_dict(config.to_transformers_dict())
    external._attn_implementation = "eager"
    ref = hf.MllamaForConditionalGeneration(external).eval()
    with torch.no_grad():
        # Exercise both cross residuals, the tile embeddings and the global vision blocks.
        for name, parameter in ref.named_parameters():
            if name.endswith((".gate", ".gate_attn", ".gate_ffn", ".cross_attn_attn_gate", ".cross_attn_mlp_gate")):
                parameter.uniform_(0.2, 0.6)
    model = MllamaForConditionalGeneration(config).eval()
    model.load_state_dict(ref.state_dict(), strict=True)

    # Image-first prompts of equal length avoid fully masked rows in the HF decoder.
    batch = MllamaProcessor(config)([
        [torch.rand(3, 16, 32), [2, 3, 4]],
        [torch.rand(3, 32, 16), [2, 3, 4]],
    ])
    assert batch["cross_attention_mask"].flatten(2).any(-1).all()
    # HF subtracts this mask from 1.0, which requires a numeric tensor.
    upstream = dict(batch, cross_attention_mask=batch["cross_attention_mask"].long())
    return model, ref, batch, upstream


@pytest.mark.parametrize("project", [False, True], ids=["tower", "projection"])
@torch.no_grad()
def test_vision_features(pair, project):
    model, ref, batch, _ = pair
    inputs = (batch["pixel_values"], batch["aspect_ratio_ids"], batch["aspect_ratio_mask"])
    actual = model.model.vision_model(*inputs)
    expected = ref.model.vision_model(*inputs).last_hidden_state
    if project:
        actual = model.model.multi_modal_projector(actual)
        expected = ref.model.multi_modal_projector(expected)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("cross", [False, True], ids=["self", "vision"])
@torch.no_grad()
def test_decoder_cache(pair, cross):
    model, ref, batch, upstream = pair
    cache = model.model.inspect(**batch, use_cache=True).past_key_values
    expected = ref(**upstream, use_cache=True).past_key_values
    text = model.config.text_config
    layers = cache.memory.layers if cross else cache.kv.layers
    assert len(layers) == len(expected.layers) == text.num_hidden_layers
    # Both caches retain decoder indices. Compare the full grid, including masked tiles.
    for i, layer in enumerate(expected.layers):
        if (i in text.cross_attention_layers) != cross:
            continue
        for name, tensor in (("key", layer.keys), ("value", layer.values)):
            torch.testing.assert_close(
                layers[i][name], tensor, atol=5e-6, rtol=3e-5,
                msg=lambda diff: f"Decoder layer {i} {name}\n{diff}",
            )


@pytest.fixture
def valid_logits(pair):
    model, ref, batch, upstream = pair
    valid = batch["attention_mask"].bool()
    return model(**batch)[valid], ref(**upstream, use_cache=False).logits[valid]


def test_all_valid_logits(valid_logits):
    actual, expected = valid_logits
    torch.testing.assert_close(actual, expected, atol=4e-6, rtol=3e-5)


def test_parameter_gradients(pair, valid_logits):
    model, ref, _, _ = pair
    actual, expected = valid_logits
    # Use the same nonuniform vector to probe every vocabulary logit at every valid token.
    direction = torch.randn_like(expected) / len(expected)
    actual.backward(direction)
    expected.backward(direction)
    weights = dict(model.named_parameters())
    reference = dict(ref.named_parameters())
    assert weights.keys() == reference.keys()
    for name, parameter in weights.items():
        grad = reference[name].grad
        assert grad is not None and parameter.grad is not None, name
        assert grad.count_nonzero() and parameter.grad.count_nonzero(), name
        torch.testing.assert_close(
            parameter.grad, grad, atol=1e-5, rtol=2e-4, msg=lambda diff: f"{name}\n{diff}",
        )


@pytest.mark.parametrize("writer", ["transformers", "coai"])
@torch.no_grad()
def test_sharded_safetensors_interchange(pair, tmp_path, writer):
    pytest.importorskip("safetensors")
    model, ref, batch, upstream = pair
    if writer == "transformers":
        ref.save_pretrained(tmp_path, safe_serialization=True, max_shard_size="150KB")
        model = AutoModelForImageTextToText.from_pretrained(tmp_path).eval()
    else:
        model.save_safetensors(tmp_path, max_shard_bytes=150_000)
        ref = hf.MllamaForConditionalGeneration.from_pretrained(
            tmp_path, local_files_only=True, attn_implementation="eager",
        ).eval()

    index = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    assert len(shards) > 1
    assert shards == {path.name for path in tmp_path.glob("*.safetensors")}
    torch.testing.assert_close(model.state_dict(), ref.state_dict(), atol=0, rtol=0)
    valid = batch["attention_mask"].bool()
    torch.testing.assert_close(
        model(**batch)[valid], ref(**upstream, use_cache=False).logits[valid], atol=5e-6, rtol=5e-5,
    )


def test_large_model_geometry_on_meta():
    external = hf.MllamaConfig(text_config={"rope_scaling": {"rope_type": "default"}})
    external._attn_implementation = "eager"
    config = MllamaConfig.from_dict(external.to_dict())
    with torch.device("meta"):
        ref = hf.MllamaForConditionalGeneration(external)
        model = MllamaForConditionalGeneration(config)
    assert all(weight.is_meta for weight in model.parameters())
    assert {k: v.shape for k, v in model.state_dict().items()} == {k: v.shape for k, v in ref.state_dict().items()}


@pytest.mark.parametrize("prepared", [False, True])
@torch.no_grad()
def test_per_image_reassembly_matches_upstream_after_marker_reordering(pair, prepared):
    model, ref, _, _ = pair
    processor = MllamaProcessor(model.config)
    a, b, c = torch.randn(3, 16, 32), torch.randn(3, 16, 16), torch.randn(3, 32, 16)
    bank = MllamaImageCache(model, max_bytes=100000, max_prepared_image_bytes=50000)
    bank.prepare([[a, b, [2, 3]]], namespace="test")
    rows = [[b, [4], a, [3, 7]], [c, b, [2, 3, 4]]]
    if prepared:
        x, y, z = bank.prepare_images([a, b, c], namespace="test")
        packed = [[y, [4], x, [3, 7]], [z, y, [2, 3, 4]]]
    else:
        packed = rows
    prompt = bank.prepare(packed, namespace="test")
    assert (bank.info().hits, bank.info().misses) == (3, 3)
    batch = processor(rows)
    batch["cross_attention_mask"] = batch["cross_attention_mask"].long()
    original = ref(**batch, use_cache=True)
    torch.testing.assert_close(model(**prompt), original.logits, atol=5e-6, rtol=3e-5)
    mem = prompt["memory"]
    live = mem.tile_mask.flatten(1).repeat_interleave(mem.patches_per_tile, dim=1)
    for i in model.config.text_config.cross_attention_layers:
        layer = original.past_key_values.layers[i]
        for key, expected in (("key", layer.keys), ("value", layer.values)):
            projected = mem.layers[i][key].transpose(1, 2)
            torch.testing.assert_close(projected[live], expected.transpose(1, 2)[live], atol=5e-6, rtol=3e-5)
    # Build independent full sequences for the suffix. Both the final group
    # and the visibility of earlier groups contribute to the text states.
    suffix = torch.tensor([[9, 8], [7, 6]])
    extended = processor([row + [tokens] for row, tokens in zip(rows, suffix.tolist(), strict=True)])
    extended["cross_attention_mask"] = extended["cross_attention_mask"].long()
    expected = ref(**extended, use_cache=False).logits[:, -2:]
    _, state = model.prefill(**prompt)
    actual, _ = model.decode(suffix, state)
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=3e-5)


@pytest.mark.parametrize("compact", [False, True])
@torch.no_grad()
def test_decode_compaction_matches_full_upstream_sequences(pair, compact):
    """Compare direct text continuation against a fresh full visual grid per answer."""
    from dataclasses import replace

    original, ref, _, _ = pair
    model = MllamaForConditionalGeneration(replace(original.config, compact_memory=compact)).eval()
    model.load_state_dict(original.state_dict(), strict=True)
    a, b, c = torch.rand(3, 16, 32), torch.rand(3, 16, 16), torch.rand(3, 32, 16)
    rows = [[a, [3], b, c, [7]], [c, b, [4], a, [2]]]
    bank = MllamaImageCache(model, max_bytes=1 << 20, indexed_tile_block=1 if compact else None)
    first, cache = bank.prefill(rows, namespace="hf", compact_decode=True)
    assert cache.memory.decode_only
    assert cache.last_route.sum(1).tolist() == [3, 2]
    answers = torch.randint(3, 115, (2, 3, 5))
    branched = model.branch_logits(answers, cache)
    for choice, answer in enumerate(answers.transpose(0, 1)):
        complete = [row + [tail] for row, tail in zip(rows, answer.tolist(), strict=True)]
        batch = MllamaProcessor(model.config)(complete)
        batch["cross_attention_mask"] = batch["cross_attention_mask"].long()
        expected = ref(**batch, use_cache=False).logits[:, -6:]
        step, updated = model.decode(answer[:, :1], cache)
        tail, _ = model.decode(answer[:, 1:], updated)
        actual = torch.cat((first[:, None], step, tail), dim=1)
        torch.testing.assert_close(actual, expected, atol=5e-6, rtol=3e-5)
        torch.testing.assert_close(branched[:, choice], expected[:, 1:], atol=5e-6, rtol=3e-5)
