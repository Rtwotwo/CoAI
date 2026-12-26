"""Resume simultaneous audio streams across delay, eviction and branching boundaries."""

import pytest
import torch

from coai import AutoConfig, AutoModelForAudioTextToAudio, MoshiForConditionalGeneration, list_architectures


@pytest.mark.parametrize("delays", [(0, 0, 0), (0, 1, 3), (2, 0, 1)])
def test_chunk_boundaries_do_not_change_responses(delays, tmp_path):
    torch.manual_seed(77)
    cfg = AutoConfig.for_model("moshi", num_codebooks=3, codebook_delays=delays, sliding_window=3)
    model = AutoModelForAudioTextToAudio.from_config(cfg).eval()
    assert isinstance(model, MoshiForConditionalGeneration)
    assert [row.model_type for row in list_architectures(task="audio_text_to_audio")] == ["moshi"]
    user = torch.randint(cfg.audio_vocab_size, (2, 3, 12))
    complete = model.generate_chunk(user)
    assert complete.text_ids.shape == (2, 12 - max(delays))
    state, index, chunks = None, 0, []
    for block in user.split((1, 2, 5, 4), dim=-1):
        result = model.generate_chunk(block, state)
        assert result.first_frame == index
        chunks.append(result)
        index += result.text_ids.size(-1)
        state = result.state
    assert state.nbytes == chunks[-2].state.nbytes
    for name in ("text_ids", "audio_codes"):
        assert torch.equal(torch.cat([getattr(chunk, name) for chunk in chunks], -1), getattr(complete, name))
    model.save_pretrained(tmp_path)
    loaded = AutoModelForAudioTextToAudio.from_pretrained(tmp_path)
    assert torch.equal(loaded.generate_chunk(user).audio_codes, complete.audio_codes)


def test_duplicate_speakers_before_delay_and_reject_stale_stream():
    torch.manual_seed(22)
    cfg = AutoConfig.for_model("moshi", num_codebooks=2, codebook_delays=(0, 3), sliding_window=4)
    model = AutoModelForAudioTextToAudio.from_config(cfg).eval()
    prompt = torch.randint(cfg.audio_vocab_size, (2, 2, 2))
    prefix = model.generate_chunk(prompt)
    assert prefix.audio_codes.shape == (2, 2, 0)
    order = torch.tensor([1, 0, 1])
    tails = torch.randint(cfg.audio_vocab_size, (3, 2, 6))
    branch = model.generate_chunk(tails, prefix.state.select(order))
    expected = model.generate_chunk(torch.cat((prompt[order], tails), -1))
    assert branch.first_frame == 0
    assert torch.equal(branch.audio_codes, expected.audio_codes)
    assert torch.equal(branch.text_ids, expected.text_ids)
    assert prefix.state.past_key_values.length == 2
    with torch.no_grad():
        model.lm_head.weight.add_(0.1)
    with pytest.raises(ValueError, match="stale"):
        model.generate_chunk(prompt, prefix.state)
    with pytest.raises(ValueError, match="vocabulary"):
        model.generate_frame(torch.full((2, 2), cfg.audio_vocab_size))
