"""Offline checks using the installed 4.57.3 processor and SmolVLM model.

https://github.com/huggingface/transformers/tree/v4.57.3/src/transformers/models/smolvlm
https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/blob/main/preprocessor_config.json
"""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from coai.models.vision_language.smolvlm import SmolVLMConfig, SmolVLMForConditionalGeneration
from coai.models.vision_language.smolvlm.configuration_smolvlm2 import smolvlm2_config
from coai.models.vision_language.smolvlm.video_smolvlm import SmolVLMVideoProcessor


@pytest.fixture
def hf(monkeypatch):
    library = pytest.importorskip("transformers")
    if library.__version__ != "4.57.3":
        pytest.skip("Reference uses Transformers 4.57.3")
    monkeypatch.setattr(library.utils.import_utils, "_librosa_available", False)
    return library


@pytest.mark.parametrize("size,width,ffn,depth,heads,kv", [
    ("256m", 576, 1536, 30, 9, 3),
    ("500m", 960, 2560, 32, 15, 5),
    ("2.2b", 2048, 8192, 24, 32, 32),
])
def test_release_shapes_against_transformers_defaults(hf, size, width, ffn, depth, heads, kv):
    # Preserve the omissions in the public JSON. In particular the 2.2B
    # checkpoint relies on Llama and SmolVLMVisionConfig head-count defaults.
    large = size == "2.2b"
    text = dict(model_type="llama", vocab_size=49280, hidden_size=width, intermediate_size=ffn,
                head_dim=64, num_hidden_layers=depth, max_position_embeddings=8192,
                pad_token_id=2, rms_norm_eps=1e-5, rope_theta=130000 if large else 100000)
    if large:
        vision = dict(image_size=384, patch_size=14, num_hidden_layers=27, intermediate_size=4304)
    else:
        vision = dict(image_size=512, patch_size=16, hidden_size=768, num_attention_heads=12)
        text.update(num_attention_heads=heads, num_key_value_heads=kv)
    imported = SmolVLMConfig.from_dict(dict(
        model_type="smolvlm", architectures=["SmolVLMForConditionalGeneration"], scale_factor=3 if large else 4,
        image_token_id=49190, pad_token_id=128002, vision_config=vision, text_config=text,
    ))
    assert imported == smolvlm2_config(size)
    upstream = hf.SmolVLMConfig(text_config=text, vision_config=vision, scale_factor=3 if large else 4,
                                image_token_id=49190, pad_token_id=128002, tie_word_embeddings=False)
    cfg = smolvlm2_config(size)
    assert cfg.text_config.rope_theta == upstream.text_config.rope_theta
    assert (cfg.text_config.num_attention_heads, cfg.text_config.num_key_value_heads) == (heads, kv)
    with torch.device("meta"):
        original = hf.SmolVLMForConditionalGeneration(upstream)
        native = SmolVLMForConditionalGeneration(cfg)
    assert cfg.image_seq_len == original.model.image_seq_len
    assert {k: p.shape for k, p in original.state_dict().items()} == {
        k: p.shape for k, p in native.state_dict().items()
    }


def test_sampling_video_resize_and_rendered_prompt(hf, monkeypatch):
    # The optional upstream video module unconditionally imports torchvision.
    # None of the native processor or model tests require that dependency.
    if not hf.utils.import_utils.is_torchvision_available():
        pytest.skip("Torchvision disabled for the upstream video processor")
    try:
        video = import_module("transformers.models.smolvlm.video_processing_smolvlm")
        processing = import_module("transformers.models.smolvlm.processing_smolvlm")
        from transformers.video_utils import VideoMetadata
    except (ImportError, RuntimeError, AttributeError) as exc:
        pytest.skip(f"Upstream video reference requires working torchvision: {exc}")
    jinja = pytest.importorskip("jinja2")
    ref = SimpleNamespace(num_frames=4, fps=1.0, max_image_size={"longest_edge": 16})
    resize = video.SmolVLMVideoProcessor.resize
    proc = SmolVLMVideoProcessor(SmolVLMConfig(), max_frames=4)
    for length, fps in [(1, 12), (13, 2), (60, 10), (61, 10), (3, .4), (177, 23.976)]:
        metadata = VideoMetadata(total_num_frames=length, fps=fps, duration=length / fps)
        expected = video.SmolVLMVideoProcessor.sample_frames(ref, metadata)
        assert proc.sample_indices(length, fps=fps) == tuple(expected.tolist())
    for h, w in [(7, 21), (24, 9), (17, 17)]:
        frames = torch.randint(0, 256, (13, 3, h, w), dtype=torch.uint8)
        clip = proc.clip(frames, fps=2)
        expected = resize(ref, frames[[2, 5, 8, 11]], video.SizeDict(longest_edge=64),
                          interpolation=video.F.InterpolationMode.LANCZOS)
        torch.testing.assert_close(clip.frames, expected.float() / 127.5 - 1, atol=2e-7, rtol=0)

    # Use the real template and expansion functions. Only spelling the fixed
    # count needs a fixture when the optional num2words package is absent.
    if processing.num2words is None:
        monkeypatch.setattr(processing, "num2words", {4: "four"}.__getitem__)
    template = jinja.Template(processing.DEFAULT_CHAT_TEMPLATE)
    messages = [dict(role="user", content=[dict(type="video"), dict(type="text", text="Describe.")])]
    prompt = template.render(messages=messages, add_generation_prompt=True)
    metadata = VideoMetadata(total_num_frames=13, fps=2, frames_indices=[2, 5, 8, 11], duration=6.5)
    info = {"pixel_values": expected[None], "video_metadata": [metadata]}
    processor = SimpleNamespace(video_token="<video>", image_seq_len=4, image_token="<image>",
                                fake_image_token="<fake_token_around_image>", global_image_token="<global-img>")
    upstream, = processing.SmolVLMProcessor.expand_text_with_video_tokens(processor, [prompt], info)
    segments = []

    class Capture:
        def encode(self, text, **kwargs):
            segments.append(text)
            return [127] * text.count("<image>") if "<image>" in text else [3]

    native = SmolVLMVideoProcessor(SmolVLMConfig(), Capture())
    segments.clear()
    native.chat([[clip, "Describe."]])
    assert "".join(segments) == upstream


@pytest.mark.parametrize("side,patch,scale", [(16, 4, 2), (384, 14, 3)])
def test_timestamped_clip_training_and_cached_logits(hf, side, patch, scale):
    torch.manual_seed(127)
    cfg = SmolVLMConfig(vision_config=dict(image_size=side, patch_size=patch, num_hidden_layers=1),
                        scale_factor=scale)
    config = hf.SmolVLMConfig.from_dict(cfg.to_transformers_dict())
    config._attn_implementation = "sdpa"
    ref = hf.SmolVLMForConditionalGeneration(config).eval()
    model = SmolVLMForConditionalGeneration(cfg).eval()
    model.load_state_dict(ref.state_dict(), strict=True)

    class Tokenizer:
        def encode(self, text, **kwargs):
            return [127] * text.count("<image>") if "<image>" in text else [3 + ord(x) % 100 for x in text]

    proc = SmolVLMVideoProcessor(cfg, Tokenizer())
    rgb = torch.randint(256, (5, 3, 12, 23), dtype=torch.uint8)
    clip = proc.clip(rgb, fps=2)
    inputs = proc.chat([[clip, "Change?"], ["Question"]], answers=["A", "B"])
    labels = inputs.pop("labels")
    mask = inputs["attention_mask"]
    positions = (mask.long().cumsum(1) - 1).masked_fill(~mask, 1)
    expected = ref(**inputs, labels=labels, position_ids=positions, use_cache=True)
    loss = model.loss(**inputs, labels=labels)
    torch.testing.assert_close(loss, expected.loss)
    loss.backward()
    expected.loss.backward()
    for name in ("model.connector.modality_projection.proj.weight",
                 "model.vision_model.embeddings.patch_embedding.weight", "lm_head.weight"):
        torch.testing.assert_close(model.get_parameter(name).grad, ref.get_parameter(name).grad,
                                   atol=3e-6, rtol=3e-5)
    logits, cache = model.prefill(**inputs)
    torch.testing.assert_close(logits, expected.logits[:, -1], atol=3e-6, rtol=3e-5)
    for i, slot in enumerate(cache.kv.layers):
        for name, tensor in zip(("key", "value"), expected.past_key_values[i], strict=True):
            torch.testing.assert_close(slot[name].transpose(1, 2)[mask], tensor.transpose(1, 2)[mask],
                                       atol=3e-6, rtol=3e-5)
    suffix = torch.tensor([[15, 21], [6, 12]])
    keys = torch.cat((mask, torch.ones_like(suffix, dtype=torch.bool)), dim=1)
    slots = torch.arange(cache.length, cache.length + 2)
    with torch.no_grad():
        result = ref(input_ids=suffix, attention_mask=keys, past_key_values=expected.past_key_values,
                     position_ids=keys.sum(1)[:, None] - 2 + torch.arange(2), cache_position=slots)
    actual, _ = model.decode(suffix, cache, cache_position=slots)
    torch.testing.assert_close(actual, result.logits, atol=3e-6, rtol=3e-5)
