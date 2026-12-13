"""Independent cache and ranking checks for the T5 decoder."""

import pytest
import torch
from torch.nn import functional as F

from coai import T5Config, T5ForConditionalGeneration


def model():
    config = T5Config(37, dim=16, heads=4, hidden_dim=32, encoder_layers=1, decoder_layers=2, eos_token_id=None)
    return T5ForConditionalGeneration(config).eval()


def test_cached_t5_and_beam_parents():
    decoder = model()
    source = torch.randint(1, 37, (2, 8))
    valid = torch.tensor([[1] * 8, [1] * 5 + [0] * 3], dtype=torch.bool)
    targets = torch.randint(37, (2, 12))
    initial = decoder.prepare_decoder_cache(source, valid)
    expected = decoder(source, targets, valid)
    first, cache = decoder.decode_step(targets[:, :5], initial)
    assert initial.length == 0 and cache.length == 5 and cache.nbytes > initial.nbytes
    assert cache.layers[0].source.key is initial.layers[0].source.key
    rows = torch.tensor([1, 1, 0])
    second, _ = decoder.decode_step(targets[rows, 5:], cache.select(rows))
    torch.testing.assert_close(first, expected[:, :5])
    torch.testing.assert_close(second, expected[rows, 5:])
    with pytest.raises(ValueError):
        model().decode_step(targets, initial)
    baseline = decoder.generate(source, 6, attention_mask=valid, use_cache=False)
    assert torch.equal(decoder.generate(source, 6, attention_mask=valid), baseline)
    beams = decoder.beam_search(source, 5, attention_mask=valid, num_beams=3)
    assert beams.sequences.shape == (2, 3, 5)
    assert (beams.scores[:, 1:] <= beams.scores[:, :-1]).all()
    scores = decoder.score_candidates(source, beams.sequences, attention_mask=valid, normalize=True)
    torch.testing.assert_close(scores, beams.scores)


def test_target_shift_and_masked_candidate_log_probs():
    decoder = model()
    source = torch.randint(1, 37, (2, 6))
    labels = torch.randint(1, 37, (2, 3, 8))
    labels[0, 1, 5:] = -100
    scores = decoder.score_candidates(source, labels)
    for choice in range(3):
        batch = labels[:, choice]
        logits = decoder(source, decoder.shift_right(batch))
        costs = F.cross_entropy(logits.transpose(1, 2), batch, reduction="none")
        torch.testing.assert_close(scores[:, choice], -costs.sum(-1))
