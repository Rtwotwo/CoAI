"""Replay checks for the two-stream schedule in https://arxiv.org/abs/2410.00037."""

from dataclasses import replace

import pytest
import torch

from coai.harness.duplex import replay_duplex
from coai.models.audio_language.moshi import MoshiConfig, MoshiForConditionalGeneration


def conversation(device="cpu", delays=(1, 3, 2), window=4):
    config = MoshiConfig(
        vocab_size=23, audio_vocab_size=11, num_codebooks=3, codebook_delays=delays,
        hidden_size=16, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        ffn_dim=32, sliding_window=window, depth_hidden_size=12, depth_num_hidden_layers=1,
        depth_num_attention_heads=2, depth_ffn_dim=24,
    )
    model = MoshiForConditionalGeneration(config).to(device).eval()
    text = torch.randint(config.vocab_size, (2, 8))
    user, assistant = torch.randint(config.audio_vocab_size, (2, 2, 3, 8))
    return model, text.to(device), user.to(device), assistant.to(device)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_interruption_inside_chunk_and_window_eviction(device):
    model, text, user, assistant = conversation(device)
    original = user.clone()
    tracks, chunks = [], []

    def record_track(module, args):
        tracks.append(tuple(t.clone() for t in args))

    def record_chunk(module, args, output):
        if output.past_key_values is not None:
            chunks.append(args[0].size(1))

    model.register_forward_pre_hook(record_track)
    model.model.register_forward_hook(record_chunk)
    report = replay_duplex(model, text, user, assistant, interrupt_at=2, chunk_size=3)
    assert chunks == [3, 3, 2] * 2
    assert len(tracks) == 2
    torch.testing.assert_close(tracks[0], (text, original, assistant))
    changed_text, changed_user, changed_assistant = tracks[1]
    assert torch.equal(changed_text, text) and torch.equal(changed_assistant, assistant)
    assert torch.equal(user, original) and torch.equal(changed_user[..., :2], original[..., :2])
    assert (changed_user[..., 2:] != original[..., 2:]).all()

    assert report.first_response_tick == 4
    assert report.audio_targets == 2 * (7 + 5 + 6)
    assert report.cache_lengths == (3, 6, 8)
    assert report.retained_frames == (3, 4, 4)
    # Two layers, K and V, two rows, two KV heads of width four, float32.
    unit = 2 * 2 * 2 * 2 * 4 * 4
    assert report.kv_bytes == (3 * unit, 4 * unit, 4 * unit)
    assert max(report.max_text_error, report.max_audio_error, report.max_prefix_error) < 2e-5
    assert report.text_delta > 0 and report.audio_delta > 0


def test_replay_completed_tracks_matches_live_kv_at_same_ticks():
    model, _, user, _ = conversation()
    state, chunks = None, []
    for part in user.split((3, 2, 3), dim=-1):
        emitted = model.generate_chunk(part, state)
        chunks.append(emitted)
        state = emitted.state

    # Eight user ticks complete five physical frames. Replay only that overlap.
    text = torch.cat([chunk.text_ids for chunk in chunks], dim=-1)
    audio = torch.cat([chunk.audio_codes for chunk in chunks], dim=-1)
    report = replay_duplex(model, text, user[..., :text.size(1)], audio, chunk_size=3)
    live = [chunk.state.past_key_values for chunk in chunks[:2]]
    assert report.cache_lengths == tuple(cache.length for cache in live)
    assert report.kv_bytes == tuple(cache.nbytes for cache in live)


def test_one_tick_chunks_and_unobserved_book():
    model, *inputs = conversation(delays=(0, 1, 8), window=None)
    args = [t.int() for t in inputs]
    report = replay_duplex(model, *args, chunk_size=1, interrupt_at=6)
    whole = replay_duplex(model, *args, chunk_size=8, interrupt_at=6)
    assert report.cache_lengths == report.retained_frames == tuple(range(1, 9))
    assert report.kv_bytes[-1] == whole.kv_bytes[0] == 8 * report.kv_bytes[0]
    assert report.audio_targets == 2 * (8 + 7)
    assert report.first_response_tick == 7
    assert report.text_delta == pytest.approx(whole.text_delta)
    assert report.audio_delta == pytest.approx(whole.audio_delta)


def test_shortest_default_interruption():
    model, *args = conversation()
    report = replay_duplex(model, *(t[..., :3] for t in args))
    assert report.interrupt_at == 0 and report.first_response_tick == 2
    with pytest.raises(ValueError, match="response tick"):
        replay_duplex(model, *(t[..., :2] for t in args))


def test_detects_lookahead_shared_by_both_paths():
    model, *args = conversation()

    def leak(module, inputs, logits):
        # At tick 3, book 1 predicts physical frame 0. Leak tick 4 into it.
        scores = logits.unflatten(0, (2, 8)).clone()
        scores[:, 3, 1] = scores[:, 4, 1]
        return scores.flatten(0, 1)

    model.depth_decoder.register_forward_hook(leak)
    with pytest.raises(AssertionError, match="pre-interruption audio"):
        replay_duplex(model, *args, chunk_size=8, interrupt_at=2)


@pytest.mark.parametrize("fault, message", [("hidden", "original text replay"), ("value", "retain")])
def test_detects_corrupt_intermediate_chunk(fault, message):
    model, *args = conversation()

    def corrupt(module, inputs, output):
        cache = output.past_key_values
        if cache is None or cache.length != 6:
            return
        if fault == "hidden":
            return output._replace(last_hidden_state=output.last_hidden_state + 1)
        layer = cache.layers[-1]
        short = dict(layer, value=layer["value"][:, :, 1:])
        return output._replace(past_key_values=replace(cache, layers=(*cache.layers[:-1], short)))

    model.model.register_forward_hook(corrupt)
    with pytest.raises(AssertionError, match=message):
        replay_duplex(model, *args, chunk_size=3)


def test_invalid_replay_schedule():
    model, *args = conversation()
    for size in (0, True, 1.5):
        with pytest.raises(ValueError, match="chunk_size"):
            replay_duplex(model, *args, chunk_size=size)
    for frame in (-1, 6):
        with pytest.raises(ValueError, match="interrupt_at"):
            replay_duplex(model, *args, interrupt_at=frame)
    with pytest.raises(ValueError, match="evaluation"):
        replay_duplex(model.train(), *args)


def test_rejects_reserved_code_even_in_unobserved_tail():
    model, text, user, assistant = conversation()
    user[..., -1] = model.config.audio_vocab_size
    with pytest.raises(ValueError, match="in-vocabulary"):
        replay_duplex(model, text, user, assistant)
