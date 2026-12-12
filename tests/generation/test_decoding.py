"""Check next-token boundaries, shared state, beam parents and generation configuration."""

from itertools import product

import pytest
import torch

from coai import CausalLM, CoAIConfig, GenerationConfig
from coai.generation import AutoregressiveDecoder
from coai.generation.logits_process import process_logits


def tiny(pattern="dense", vocab=13):
    return CausalLM(CoAIConfig(
        vocab, dim=16, hidden_dim=24, layers=1, heads=4, kv_heads=2, patterns=(pattern,),
        attention_steps=2, loop_mode="gated", window=3,
    )).eval()


@pytest.mark.parametrize("pattern", ["dense", "rwkv", "dilated", "pyramid", "relative", "window"])
def test_fork_append_and_streaming(pattern):
    model = tiny(pattern)
    ids = torch.randint(13, (2, 7))
    decoder = AutoregressiveDecoder(model)
    prefix = decoder.prefill(ids)
    rows = torch.tensor([1, 1, 0])
    extra = torch.randint(13, (3, 3))
    branch = decoder.append(prefix.select(rows), extra)
    torch.testing.assert_close(branch.logits, model(torch.cat((ids[rows], extra), 1))[:, -1])
    assert prefix.cache.length == 7
    streamed = list(model.stream_generate(ids, 4))
    torch.testing.assert_close(torch.cat([ids, *streamed], 1), model.generate(ids, 4, use_cache=False))
    assert model.generate(ids, 0) is ids
    assert not list(model.stream_generate(ids, 0))


@pytest.mark.parametrize("pattern", ["dense", "rwkv", "pyramid"])
def test_beam_matches_exhaustive_two_step_search(pattern):
    # Width equals vocabulary, so no first-step candidate can be pruned.
    model = tiny(pattern, 5)
    ids = torch.tensor([[0, 1, 2], [1, 4, 3]])
    candidates = torch.tensor(list(product(range(5), repeat=2)))
    reference = model.beam_search(ids, 2, num_beams=5, length_penalty=0)
    for i, row in enumerate(ids):
        sequence = torch.cat((row[None].expand(25, -1), candidates), dim=1)
        logits = model(sequence[:, :-1])[:, -2:].log_softmax(-1)
        scores = logits.gather(-1, candidates[..., None]).squeeze(-1).sum(-1)
        best, indices = scores.topk(5)
        torch.testing.assert_close(reference.scores[i], best)
        torch.testing.assert_close(reference.sequences[i], sequence[indices])
    uncached = model.beam_search(ids, 2, num_beams=5, length_penalty=0, use_cache=False)
    torch.testing.assert_close(reference.sequences, uncached.sequences)
    torch.testing.assert_close(reference.scores, uncached.scores)


def test_end_of_sequence_stays_frozen_and_scores_do_not_accumulate():
    model = tiny(vocab=7)
    ids = torch.tensor([[1, 3, 4]])
    logits = model(ids)[0, -1].log_softmax(-1)
    eos = logits.argmax().item()
    result = model.beam_search(ids, 5, num_beams=3, eos_token_id=eos, length_penalty=0)
    assert result.lengths[0, 0] == 1
    assert result.sequences[0, 0, 3:].eq(eos).all()
    torch.testing.assert_close(result.scores[0, 0], logits[eos])
    delayed = model.generate(ids, 3, min_new_tokens=2, eos_token_id=eos)
    assert delayed[0, 3:5].ne(eos).all()


def test_config_round_trip_and_overrides(tmp_path):
    model = tiny()
    ids = torch.tensor([[3, 3, 1]])
    settings = GenerationConfig(max_new_tokens=3, num_beams=3, repetition_penalty=1.2)
    model.save_pretrained(tmp_path)
    settings.save_pretrained(tmp_path)
    restored = GenerationConfig.from_pretrained(tmp_path)
    assert settings == restored
    result = model.generate(ids, generation_config=restored)
    expected = model.beam_search(ids, 3, num_beams=3, repetition_penalty=1.2)
    torch.testing.assert_close(result, expected.sequences[:, 0])
    assert model.generate(ids, 1, generation_config=restored).size(1) == 4
    assert restored.max_new_tokens == 3
    with pytest.raises(ValueError):
        list(model.stream_generate(ids, generation_config=restored))


def test_processor_does_not_mutate_state_or_repeat_a_penalty():
    tokens = torch.tensor([[1, 1, 2]])
    scores = torch.tensor([[2., 4., -2., 6.]])
    config = GenerationConfig(repetition_penalty=2., min_new_tokens=1, eos_token_id=0)
    actual = process_logits(tokens, scores, 0, config)
    torch.testing.assert_close(actual, torch.tensor([[-torch.inf, 2., -4., 6.]]))
    torch.testing.assert_close(scores, torch.tensor([[2., 4., -2., 6.]]))
