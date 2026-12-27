"""Check Llama 4 tile fingerprints and physical decoder boundaries.

https://github.com/meta-llama/llama-models/blob/main/models/llama4/prompt_format.md
https://docs.vllm.ai/en/latest/design/prefix_caching/
"""

import torch

from coai import Llama4Config, Llama4ForConditionalGeneration, Llama4TextConfig
from coai.generation.prefix import MultimodalPrefixCache, features
from coai.generation.prefix.plan import block_identity
from coai.models.vision_language.llama4_vl import prefix_llama4_vl


def _model():
    torch.manual_seed(109)
    text = Llama4TextConfig(attention_chunk_size=4, floor_scale=3, pad_token_id=0)
    return Llama4ForConditionalGeneration(Llama4Config(text_config=text)).eval()


def test_one_pixel_fingerprint_per_tile_even_on_projection_hits(monkeypatch):
    model = _model()
    cfg = model.config
    cache = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    pixels = torch.randn(2, 3, 16, 16)
    ids = torch.tensor([[1] + [cfg.image_token_id] * (2 * cfg.image_seq_length)])
    prompt = dict(input_ids=ids, pixel_values=pixels)
    scanned = []

    def record(tokens, **kwargs):
        image = kwargs.get("pixels")
        if image is not None:
            scanned.append(image.data_ptr())
        return block_identity(tokens, **kwargs)

    # Count pixel reads in both the planner and ProjectedInput.image.
    monkeypatch.setattr(prefix_llama4_vl, "block_identity", record)
    monkeypatch.setattr(features, "block_identity", record)
    expected = [tile.data_ptr() for tile in pixels]
    cold = cache.prefill(prompt, namespace="a")
    assert cold.usage.projected_misses == 2
    assert scanned == expected

    scanned.clear()
    ids[0, 0] = 5
    changed = cache.prefill(prompt, namespace="a")
    assert changed.usage.matched_tokens == (0,)
    assert changed.usage.projected_hits == 2
    assert scanned == expected
    torch.testing.assert_close(changed.logits, model.prefill(**prompt)[0])


def test_shifted_tile_after_shared_prefix_reuses_only_its_projection():
    model = _model()
    cfg = model.config
    cache = MultimodalPrefixCache(model, max_bytes=1 << 20, max_feature_bytes=1 << 16, coalesce_kv=True)
    pixels = torch.randn(1, 3, 16, 16).repeat(2, 1, 1, 1)
    tile = [cfg.image_token_id] * cfg.image_seq_length

    def request(tail, namespace="a"):
        ids = torch.tensor([[1] + tile + tail + [7]])
        prompt = dict(input_ids=ids, attention_mask=ids.ne(0), pixel_values=pixels)
        result = cache.prefill(prompt, namespace=namespace)
        expected, snapshot = model.prefill(**prompt)
        torch.testing.assert_close(result.logits, expected)
        torch.testing.assert_close(result.cache.key_mask, snapshot.key_mask)
        return result.usage

    cold = request(tile + [0])
    assert cold.projected_misses == cold.coalesced_images == 1
    # Move only the second tile. The compact IDs, parent and final text column agree.
    shifted = request([0] + tile)
    assert shifted.matched_tokens == (1 + len(tile),)
    assert shifted.projected_hits == 1 and shifted.projected_misses == 0
    other = request([0] + tile, namespace="b")
    assert other.matched_tokens == (0,) and other.projected_hits == 0
    assert other.projected_misses == other.coalesced_images == 1

    pixels[1, 0, 0, 0] += 1
    edited = request([0] + tile)
    assert edited.matched_tokens == (1 + len(tile),)
    assert edited.projected_misses == 1 and edited.projected_hits == 0
    replay = request([0] + tile)
    assert replay.computed_tokens == replay.projected_hits == replay.projected_misses == 0


def test_strided_tiles_preserve_exact_bits_and_projection_format():
    model = _model()
    cfg = model.config
    ids = torch.full((2, cfg.image_seq_length), cfg.image_token_id)
    pixels = torch.zeros(2, 3, 16, 16, dtype=torch.bfloat16).transpose(-1, -2)
    pixels[:, 0, 1, 2] = 1
    pixels[1, 0, 0, 0] = -0.0
    rows, _ = model.plan_prefix(dict(input_ids=ids, pixel_values=pixels), block_size=1)
    first, second = (row.blocks[0] for row in rows)
    assert first.identity != second.identity
    assert first.projection.identity != second.projection.identity
    for i, block in enumerate((first, second)):
        expected = features.ProjectedInput.image(pixels[i:i + 1].contiguous(), (cfg.image_seq_length,))
        assert block.projection.identity == expected.identity
        assert block.projection.pixels.data_ptr() == pixels[i].data_ptr()

    # Reinterpret exactly the same bytes with a different floating-point dtype.
    half, _ = model.plan_prefix(dict(input_ids=ids, pixel_values=pixels.view(torch.float16)), block_size=1)
    assert half[0].blocks[0].identity != first.identity
    assert half[0].blocks[0].projection.identity != first.projection.identity
