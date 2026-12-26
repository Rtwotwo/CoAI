"""Offline checks with local, randomly initialized Transformers 4.57.3 Mimi weights.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mimi/modeling_mimi.py
https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/lm.py
"""

import pytest
import torch
from torch.nn import functional as F

from coai.models.audio_language.moshi import MoshiConfig, MoshiForConditionalGeneration
from coai.models.audio_language.moshi.codec import MoshiCodec


@pytest.fixture
def codec(monkeypatch):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "4.57.3":
        pytest.skip("Requires Transformers 4.57.3")
    for flag in ("_librosa_available", "_torchvision_available"):
        monkeypatch.setattr(hf.utils.import_utils, flag, False)

    mimi = hf.MimiModel(hf.MimiConfig(
        hidden_size=8, num_filters=2, upsample_groups=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, intermediate_size=16,
        num_quantizers=4, codebook_size=16, codebook_dim=8, vector_quantization_hidden_dimension=8,
    ))
    # Fresh Mimi centroids are all zero. Give the two tracks distinguishable codes.
    for name, buffer in mimi.named_buffers():
        if name.endswith("codebook.embed_sum"):
            buffer.normal_()
    cfg = MoshiConfig(audio_vocab_size=16, num_codebooks=3, codebook_delays=(0, 1, 2))
    return MoshiCodec(mimi, cfg)


@pytest.mark.parametrize("samples, frames", [(1, 1), (1919, 1), (1920, 1), (1921, 2), (5760, 3)])
@torch.no_grad()
def test_matches_mimi_on_complete_and_partial_frames(codec, samples, frames):
    mimi = codec.mimi
    assert (codec.sampling_rate, codec.frame_rate, codec.frame_size) == (24000, 12.5, 1920)
    assert codec.frame_count(samples) == mimi.get_encoded_length(torch.tensor(samples)).item() == frames
    waveform = torch.randn(2, 1, samples)
    padded = F.pad(waveform, (0, frames * 1920 - samples))
    expected = mimi.encode(padded, num_quantizers=3).audio_codes
    codes = codec.encode(waveform, sampling_rate=24000)
    assert codes.shape == (2, 3, frames) and codes.dtype == torch.long
    assert torch.equal(codes, expected)
    full = codec.decode(codes)
    assert full.shape == padded.shape
    torch.testing.assert_close(full, mimi.decode(expected).audio_values)
    cropped = codec.decode(codes, num_samples=samples)
    mask = torch.ones_like(waveform, dtype=torch.bool)
    assert cropped.shape == waveform.shape
    torch.testing.assert_close(cropped, mimi.decode(expected, padding_mask=mask).audio_values)


def test_codec_geometry_and_alignment(codec, monkeypatch):
    mimi = codec.mimi
    with pytest.raises(ValueError, match="audio_vocab_size"):
        MoshiCodec(mimi, MoshiConfig(audio_vocab_size=32))
    with pytest.raises(ValueError, match="num_codebooks"):
        MoshiCodec(mimi, MoshiConfig(audio_vocab_size=16, num_codebooks=5))
    monkeypatch.setattr(mimi.config, "num_semantic_quantizers", 2)
    with pytest.raises(ValueError, match="num_codebooks"):
        MoshiCodec(mimi, MoshiConfig(audio_vocab_size=16, num_codebooks=1))
    monkeypatch.setattr(mimi.config, "_frame_rate", 10.0)
    with pytest.raises(ValueError, match="frame_rate"):
        MoshiCodec(mimi, codec.config)


def test_invalid_waveforms_codes_and_crops(codec):
    wave = torch.randn(1, 1, 2200)
    with pytest.raises(ValueError, match="same shape"):
        codec.encode_pair(wave, wave[..., :-1], sampling_rate=24000)
    with pytest.raises(ValueError, match="dtype"):
        codec.encode_pair(wave, wave.long(), sampling_rate=24000)
    with pytest.raises(ValueError, match="sampling_rate"):
        codec.encode(wave, sampling_rate=16000)
    for bad in (wave[:, 0], wave[..., :0], wave.expand(-1, 2, -1), wave.long()):
        with pytest.raises(ValueError, match="waveform|dtype"):
            codec.encode(bad, sampling_rate=24000)

    codes = torch.zeros(1, 3, 2, dtype=torch.long)
    for bad in (codes[:, :2], codes[..., :0], codes.float(), codes - 1, codes + 16):
        with pytest.raises(ValueError, match="codes"):
            codec.decode(bad)
    for length in (0, 1920, 3841, 3840.0):
        with pytest.raises(ValueError, match="num_samples"):
            codec.decode(codes, num_samples=length)


def test_two_speakers_joint_training_and_offline_generation(codec):
    cfg = codec.config
    model = MoshiForConditionalGeneration(cfg)
    user, moshi = torch.randn(2, 2, 1, 9143)
    incoming, target = codec.encode_pair(user, moshi, sampling_rate=24000)
    assert not torch.equal(incoming, target)
    for wave, codes in ((user, incoming), (moshi, target)):
        assert torch.equal(codes, codec.encode(wave, sampling_rate=24000))

    frames = incoming.size(-1)
    text = torch.randint(cfg.vocab_size, (2, frames))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    out = model(text, incoming, target, text_labels=text, audio_labels=target)
    torch.testing.assert_close(out.loss, out.text_loss + out.audio_loss)
    assert torch.isfinite(out.loss)
    for k, delay in enumerate(cfg.codebook_delays):
        assert torch.equal(out.audio_mask[:, k], (torch.arange(frames) + delay < frames).expand_as(text))
    out.loss.backward()
    assert all(table.weight.grad.abs().sum() > 0 for table in model.model.audio_embeddings)
    assert model.lm_head.weight.grad.abs().sum() > 0
    assert model.depth_decoder.lm_heads.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in codec.mimi.parameters())
    optimizer.step()

    # Extend the user waveform with silence so the last delayed books can finish.
    model.eval()
    delay = max(cfg.codebook_delays)
    extra = (frames + delay) * codec.frame_size - user.size(-1)
    context = codec.encode(F.pad(user, (0, extra)), sampling_rate=24000)
    assert torch.equal(context[..., :frames], incoming)
    state = None
    steps = []
    for user_frame in context.unbind(-1):
        step = model.generate_frame(user_frame, state)
        state = step.state
        steps.append(step)
    assert all(s.audio_codes is None and s.text_ids is None for s in steps[:delay])
    chunk = model.generate_chunk(context)
    assert chunk.first_frame == 0
    assert torch.equal(chunk.text_ids, torch.stack([s.text_logits.argmax(-1) for s in steps[:frames]], -1))
    reply = chunk.audio_codes
    assert reply.shape == target.shape
    for k, offset in enumerate(cfg.codebook_delays):
        expected = torch.stack([s.audio_logits[:, k].argmax(-1) for s in steps[offset:offset + frames]], -1)
        assert torch.equal(reply[:, k], expected)
    audio = codec.decode(reply, num_samples=user.size(-1))
    assert audio.shape == user.shape and torch.isfinite(audio).all()
    assert not audio.requires_grad
