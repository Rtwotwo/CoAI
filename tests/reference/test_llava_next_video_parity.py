"""CPU comparisons against the installed Transformers 4.57.3 implementation.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llava_next_video/modeling_llava_next_video.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/modeling_rope_utils.py
"""

import pytest
import torch

from coai.models.vision_language.llava_next_video import (
    LlavaNextVideoConfig, LlavaNextVideoForConditionalGeneration, LlavaNextVideoProcessor,
)


hf = pytest.importorskip("transformers")
pytestmark = pytest.mark.skipif(hf.__version__ != "4.57.3", reason="Reference targets Transformers 4.57.3")


def pair(mode="average", selection=-2, scaled=True):
    """Build a tiny eager CLIP and grouped-query Llama with identical FP32 parameters."""
    torch.manual_seed(17)
    config = hf.LlavaNextVideoConfig(
        vision_config=dict(model_type="clip_vision_model", image_size=8, patch_size=2, hidden_size=16,
                           intermediate_size=37, num_hidden_layers=3, num_attention_heads=4),
        text_config=dict(model_type="llama", vocab_size=79, hidden_size=24, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         pad_token_id=0, max_position_embeddings=128, rms_norm_eps=1e-5,
                         rope_scaling={"type": "linear", "factor": 2.5} if scaled else None),
        image_grid_pinpoints=[[8, 16], [16, 8], [16, 16], [24, 8], [8, 24]],
        image_token_index=78, video_token_index=77, pad_token_id=0, image_seq_length=16,
        vision_feature_layer=selection, spatial_pool_mode=mode, spatial_pool_stride=2,
    )
    config._attn_implementation = "eager"
    reference = hf.LlavaNextVideoForConditionalGeneration(config).eval()
    native_config = LlavaNextVideoConfig.from_dict(config.to_dict())
    weights = {name: param.clone() for name, param in reference.state_dict().items()}
    native = LlavaNextVideoForConditionalGeneration.from_state_dict(native_config, weights)
    assert native.state_dict().keys() == reference.state_dict().keys()
    return native, reference


def close(actual, expected):
    """Apply the same strict CPU tolerances to intermediate tensors and logits."""
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def positions(mask):
    """Give both decoders identical logical coordinates on padded inputs."""
    return (mask.long().cumsum(1) - 1).masked_fill(~mask, 1)


@pytest.mark.parametrize("mode,selection,scaled", [
    ("average", -2, True), ("max", [0, -1, -2], False), ("conv", -1, True),
])
def test_mixed_projections_logits_and_gradients(mode, selection, scaled):
    """Compare CLIP paths, pooled frames, fusion, shifted loss and every gradient."""
    native, reference = pair(mode, selection, scaled)
    a, b = torch.randn(3, 7, 14), torch.randn(3, 17, 11)
    clip = torch.randn(3, 3, 8, 8)
    rows = [[[1], clip, a, [5], -clip], [[1], b, [4]], [[1], clip.flip(0), [6]], [[1, 7]]]
    batch = LlavaNextVideoProcessor(native.config)(rows, answers=[[3, 2], [6, 5], [4], [5]])
    batch["position_ids"] = positions(batch["attention_mask"])
    images, videos = batch.pop("pixel_values"), batch.pop("pixel_values_videos")
    with torch.no_grad():
        direct = native.encode_video_frames(videos.flatten(0, 1))
        blocks = reference.get_video_features(videos)
        close(direct, torch.cat(blocks))
        for actual, expected in zip(native.get_video_features(videos), blocks, strict=True):
            close(actual, expected)
    x, y = images.clone().requires_grad_(), images.clone().requires_grad_()
    u, v = videos.clone().requires_grad_(), videos.clone().requires_grad_()
    actual = native.inspect(**batch, pixel_values=x, pixel_values_videos=u, output_hidden_states=True)
    expected = reference(**batch, pixel_values=y, pixel_values_videos=v, output_hidden_states=True, use_cache=False)
    close(actual.video_hidden_states, expected.video_hidden_states)
    close(actual.image_hidden_states, expected.image_hidden_states)
    close(actual.logits, expected.logits)
    close(actual.loss, expected.loss)
    for left, right in zip(actual.hidden_states, expected.hidden_states, strict=True):
        close(left, right)
    actual.loss.backward()
    expected.loss.backward()
    close(x.grad, y.grad)
    close(u.grad, v.grad)
    assert u.grad.flatten(2).norm(dim=2).gt(0).all()
    params = dict(native.named_parameters())
    for name, param in reference.named_parameters():
        if param.grad is None:
            assert params[name].grad is None, name
        else:
            close(params[name].grad, param.grad)


@pytest.mark.parametrize("padding_side", ["left", "right"])
@torch.no_grad()
def test_scaled_rope_kv_and_incremental_logits(padding_side):
    """Check every cached key and value after prefill and two text extensions."""
    native, reference = pair()
    clip, image = torch.randn(2, 3, 8, 8), torch.randn(3, 14, 7)
    batch = LlavaNextVideoProcessor(native.config)(
        [[[1], image, clip, [5]], [[1], -clip, [3]], [[1, 4]]], padding_side=padding_side,
    )
    mask = batch["attention_mask"]
    expected = reference(**batch, position_ids=positions(mask), use_cache=True)
    logits, cache = native.prefill(**batch)
    last = torch.arange(mask.size(1)).masked_fill(~mask, -1).amax(1)
    close(logits, expected.logits[torch.arange(len(mask)), last])
    close(native.language_model.rotary_emb.inv_freq, reference.language_model.rotary_emb.inv_freq)

    def check_kv():
        """Compare full physical histories, including padding and all GQA heads."""
        assert len(cache.kv.layers) == len(expected.past_key_values)
        for i, layer in enumerate(cache.kv.layers):
            key, value = expected.past_key_values[i]
            close(layer["key"], key)
            close(layer["value"], value)

    check_kv()
    for tokens in (torch.tensor([[8, 5], [4, 3], [6, 5]]), torch.tensor([[2], [7], [5]])):
        mask = torch.cat((mask, torch.ones_like(tokens, dtype=torch.bool)), 1)
        slots = torch.arange(cache.length, mask.size(1))
        expected = reference(input_ids=tokens, attention_mask=mask, position_ids=positions(mask)[:, -tokens.size(1):],
                             cache_position=slots, past_key_values=expected.past_key_values, use_cache=True)
        logits, cache = native.decode(tokens, cache, attention_mask=mask, cache_position=slots)
        close(logits, expected.logits)
        check_kv()
