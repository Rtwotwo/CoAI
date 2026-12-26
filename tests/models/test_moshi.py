"""Training, alignment and incremental Moshi inference with synthetic codec tokens.

https://github.com/kyutai-labs/moshi/blob/main/moshi/moshi/models/lm.py
"""

from dataclasses import FrozenInstanceError

import pytest
import torch
from torch.nn import functional as F

from coai.models.audio_language.moshi import MoshiConfig, MoshiForConditionalGeneration, MoshiModel


def batch(cfg, frames=8, device="cpu"):
    text = torch.randint(cfg.vocab_size, (2, frames), device=device)
    user, moshi = torch.randint(cfg.audio_vocab_size, (2, 2, cfg.num_codebooks, frames), device=device)
    return text, user, moshi


def test_configuration_and_native_restore(tmp_path):
    cfg = MoshiConfig(num_codebooks=3, codebook_delays=[0, 1, 2])
    assert cfg.model_type == "moshi" and cfg.codebook_delays == (0, 1, 2)
    with pytest.raises(FrozenInstanceError):
        cfg.hidden_size = 1
    for options in (
        dict(num_codebooks=0), dict(codebook_delays=(0,)), dict(codebook_delays=(0, -1, 0, 0)),
        dict(hidden_size=12), dict(depth_num_attention_heads=3), dict(depth_ffn_dim=15),
        dict(num_key_value_heads=3), dict(depth_num_key_value_heads=0), dict(sliding_window=0),
    ):
        with pytest.raises(ValueError):
            MoshiConfig(**options)
    model = MoshiForConditionalGeneration(cfg).eval()
    args = batch(cfg)
    model.save_pretrained(tmp_path)
    restored = MoshiForConditionalGeneration.from_pretrained(tmp_path)
    assert restored.config == cfg
    torch.testing.assert_close(restored(*args), model(*args))


def test_codec_boundary():
    model = MoshiForConditionalGeneration(MoshiConfig())
    text, user, moshi = batch(model.config)
    with pytest.raises(ValueError, match="user_audio_codes"):
        model(text, user.float(), moshi)
    with pytest.raises(ValueError, match="moshi_audio_codes"):
        model(text, user, moshi[:, :-1])
    with pytest.raises(ValueError, match="user_audio_codes"):
        model.generate_frame(user)
    with pytest.raises(ValueError, match="Temperatures"):
        model.generate_frame(user[..., 0], text_temperature=-1)


def test_aligned_loss_masks_and_gradients():
    cfg = MoshiConfig(num_codebooks=3, codebook_delays=(0, 1, 3))
    model = MoshiForConditionalGeneration(cfg)
    text, user, moshi = batch(cfg, frames=4)
    labels, targets = text.clone(), moshi.clone()
    labels[:, 1] = -100
    targets[:, 1, 0] = -100
    out = model(text, user, moshi, text_labels=labels, audio_labels=targets)
    mask = torch.tensor([[True] * 4, [True] * 3 + [False], [True, False, False, False]])
    assert torch.equal(out.audio_mask, mask.expand_as(moshi))
    assert not out.audio_logits[~out.audio_mask].any()
    expected_text = F.cross_entropy(out.logits.transpose(1, 2), labels)
    expected_audio = F.cross_entropy(out.audio_logits[out.audio_mask], targets[out.audio_mask])
    torch.testing.assert_close(out.text_loss, expected_text)
    torch.testing.assert_close(out.audio_loss, expected_audio)
    torch.testing.assert_close(out.loss, expected_text + expected_audio)
    out.loss.backward()
    for param in model.parameters():
        assert param.grad is not None and param.grad.isfinite().all()
    for table in model.model.audio_embeddings:
        assert table.weight.grad.abs().sum() > 0
    ignored = model(text, user, moshi, audio_labels=torch.full_like(moshi, -100))
    assert ignored.loss.item() == 0 and ignored.text_loss is None
    torch.testing.assert_close(ignored.audio_logits, out.audio_logits)
    assert model.loss(text[:, :1], user[..., :1], moshi[..., :1]).isfinite()


def test_temporal_and_depth_causality():
    cfg = MoshiConfig()
    model = MoshiForConditionalGeneration(cfg).eval()
    text, user, moshi = batch(cfg)
    out = model(text, user, moshi)
    for index, source in enumerate((text, user, moshi)):
        changed = [text, user, moshi]
        changed[index] = source.clone()
        size = cfg.vocab_size if source is text else cfg.audio_vocab_size
        changed[index][..., 3:] = (source[..., 3:] + 1) % size
        other = model(*changed)
        torch.testing.assert_close(other.logits[:, :4], out.logits[:, :4])
        assert not torch.allclose(other.logits[:, 4], out.logits[:, 4])
        for k, delay in enumerate(cfg.codebook_delays):
            end = 3 - delay
            torch.testing.assert_close(other.audio_logits[:, k, :end], out.audio_logits[:, k, :end])

    # At tick 3 the second residual sees the first residual from physical
    # frame 2. Its own target and all later codebooks must stay invisible.
    changed = moshi.clone()
    changed[:, 1, 2] = (changed[:, 1, 2] + 1) % cfg.audio_vocab_size
    other = model(text, user, changed)
    torch.testing.assert_close(other.audio_logits[:, 1, 2], out.audio_logits[:, 1, 2])
    assert not torch.allclose(other.audio_logits[:, 2, 2], out.audio_logits[:, 2, 2])
    torch.testing.assert_close(other.logits[:, :4], out.logits[:, :4])


@pytest.mark.parametrize("window", [None, 1, 3])
def test_cached_suffix_matches_full_window(window):
    cfg = MoshiConfig(sliding_window=window, num_key_value_heads=2)
    model = MoshiModel(cfg).eval()
    args = batch(cfg)
    full = model(*args).last_hidden_state
    prefix = model(*(t[..., :5] for t in args), use_cache=True)
    cache = prefix.past_key_values
    suffix = model(*(t[..., 5:] for t in args), past_key_values=cache, use_cache=True)
    torch.testing.assert_close(suffix.last_hidden_state, full[:, 5:])
    assert cache.length == 5 and suffix.past_key_values.length == 8
    for layer in cache.layers:
        assert layer["key"].shape == (2, 2, window or 5, 16)
    with pytest.raises(ValueError, match="different model"):
        MoshiModel(cfg)(*args, past_key_values=cache)


@pytest.mark.parametrize("delays", [(0,), (0, 1, 1), (0, 2, 1, 2)])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@torch.no_grad()
def test_stream_matches_teacher_forcing_and_delay_order(delays, device):
    cfg = MoshiConfig(
        num_codebooks=len(delays), codebook_delays=delays, sliding_window=3,
        num_key_value_heads=2, depth_num_key_value_heads=2,
    )
    model = MoshiForConditionalGeneration(cfg).to(device).eval()
    text, user, moshi = batch(cfg, device=device)
    steps, state = [], None
    for i, frame in enumerate(user.unbind(-1)):
        out = model.generate_frame(frame, state)
        steps.append(out)
        state = out.state
        assert state.past_key_values.length == i + 1
        assert state.user_history.size(-1) == state.generated_history.size(-1) == max(delays) + 1
        text[:, i] = out.text_logits.argmax(-1)
        for k, delay in enumerate(delays):
            if i >= delay:
                moshi[:, k, i - delay] = out.audio_logits[:, k].argmax(-1)
        if i < max(delays):
            assert out.text_ids is None and out.audio_codes is None
        else:
            t = i - max(delays)
            assert torch.equal(out.text_ids, text[:, t:t + 1])
            assert torch.equal(out.audio_codes, moshi[..., t:t + 1])

    forced = model(text, user, moshi)
    torch.testing.assert_close(torch.stack([s.text_logits for s in steps], 1), forced.logits)
    for k, delay in enumerate(delays):
        streaming = torch.stack([s.audio_logits[:, k] for s in steps[delay:]], 1)
        torch.testing.assert_close(streaming, forced.audio_logits[:, k, :streaming.size(1)])


def test_stream_branching_has_no_lookahead():
    cfg = MoshiConfig()
    model = MoshiForConditionalGeneration(cfg).eval()
    _, user, _ = batch(cfg)
    state = model.generate_frame(user[..., :1]).state
    left = model.generate_frame(user[..., 1], state)
    right = model.generate_frame((user[..., 1] + 1) % cfg.audio_vocab_size, state)
    torch.testing.assert_close(left.text_logits, right.text_logits)
    torch.testing.assert_close(left.audio_logits, right.audio_logits)
    a = model.generate_frame(user[..., 2], left.state)
    b = model.generate_frame(user[..., 2], right.state)
    assert not torch.allclose(a.text_logits, b.text_logits)
    assert state.past_key_values.length == 1
    with pytest.raises(ValueError, match="different model"):
        MoshiForConditionalGeneration(cfg).generate_frame(user[..., 0], state)

    def sample():
        return model.generate_frame(
            user[..., 1], state, text_temperature=0.7, audio_temperature=0.8,
            generator=torch.Generator().manual_seed(481),
        )
    torch.testing.assert_close(sample().state.generated_history, sample().state.generated_history)
