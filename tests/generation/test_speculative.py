"""Speculative decoding against greedy, categorical and uncached references."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from coai import CausalLM, CoAIConfig
from coai.generation import speculative_generate
from coai.generation.speculative import _correction, _verify


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def tiny(pattern="dense", vocab=17):
    return CausalLM(CoAIConfig(
        vocab, dim=16, hidden_dim=32, layers=1, heads=2, kv_heads=1,
        patterns=(pattern,), window=3, tie_embeddings=False,
    ))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("pattern", ["dense", "window", "rwkv", "mla"])
def test_greedy_repair_never_leaks_rejected_tokens(device, pattern):
    torch.manual_seed(104)
    target = tiny(pattern).to(device).eval()
    draft = tiny().to(device).eval()
    prompt = torch.tensor([[1, 2, 5, 4], [2, 3, 4, 9]], device=device)
    expected = target.generate(prompt, 9, use_cache=False, temperature=0.)
    generator = torch.Generator(device=device).manual_seed(5)
    saved = generator.get_state()
    target.train()
    target.output.eval()
    for cached in (True, False):
        result = speculative_generate(target, draft, prompt, 9, draft_tokens=3,
                                      use_cache=cached, generator=generator, fallback_after=None)
        torch.testing.assert_close(result.sequences, expected)
        assert result.lengths.tolist() == [13, 13]
        assert result.corrections.sum() > 0
        assert (result.accepted <= result.proposed).all()
        assert target.training and not target.output.training and not draft.training
    assert torch.equal(generator.get_state(), saved)


@pytest.mark.parametrize("temperature", [0., .75])
def test_identical_model_accepts_every_proposal_and_fuses_bonus(temperature):
    model = tiny().eval()
    prompt = torch.tensor([[1, 2]])
    result = speculative_generate(model, deepcopy(model), prompt, 12, draft_tokens=3,
                                  temperature=temperature, generator=torch.Generator().manual_seed(123))
    assert result.acceptance_rate == 1
    assert result.accepted.item() == 9
    assert result.corrections.item() == 0
    assert result.target_calls.item() == 3
    assert result.sequences.size(1) == 14


@pytest.mark.parametrize("device", DEVICES)
def test_seeded_rejection_paths_match_no_cache(device):
    torch.manual_seed(8)
    target, draft = tiny("window").to(device), tiny("rwkv").to(device)
    with torch.no_grad():
        target.output.weight.mul_(10)
        draft.output.weight.mul_(10)
    results = [
        speculative_generate(
            target, draft, torch.tensor([[1, 2], [1, 9]], device=device), 15,
            draft_tokens=4, temperature=.7, use_cache=cached,
            generator=torch.Generator(device=device).manual_seed(501),
        ) for cached in (True, False)
    ]
    assert results[0].corrections.sum() > 0
    for key in ("sequences", "lengths", "accepted", "proposed", "corrections"):
        torch.testing.assert_close(getattr(results[0], key), getattr(results[1], key))


def test_exact_categorical_mass_and_first_rejection():
    q = torch.tensor([[.6, .1, .3, 0.], [.15, .25, .15, .45]], dtype=torch.double)
    p = torch.tensor([[.1, .5, .2, .2], [.25, .25, .05, .45]], dtype=torch.double)
    accepted = torch.minimum(q, p)
    residual = _correction(p, q)
    torch.testing.assert_close(accepted + (1 - accepted.sum(-1, True)) * residual, p)
    assert residual[0, 0] == residual[0, 2] == 0
    with pytest.raises(FloatingPointError):
        _correction(p, p)
    generator = torch.Generator().manual_seed(99)
    p = torch.eye(4, dtype=torch.double)
    q = p[[0, 3, 0, 1]]
    length, token = _verify(torch.tensor([0, 3, 0, 1]), p, q, False, generator)
    assert length == 1 and token.item() == 1


class TransitionModel(nn.Module):
    """Deterministic finite-state decoder for exact EOS and alignment tests."""

    def __init__(self, transitions):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=len(transitions))
        self.register_buffer("matrix", torch.eye(len(transitions))[transitions])
        self.output = nn.Identity()

    def encode(self, tokens):
        return self.matrix[tokens]


@pytest.mark.parametrize("draft_map", [[1, 2, 3, 3], [3, 0, 0, 1]])
def test_accepted_and_repaired_eos_with_distinct_row_lengths(draft_map):
    target = TransitionModel([1, 2, 3, 3])
    result = speculative_generate(target, TransitionModel(draft_map), torch.tensor([[2], [0]]), 8,
                                  draft_tokens=3, eos_token_id=3, pad_token_id=0, use_cache=False)
    assert result.sequences.tolist() == [[2, 3, 0, 0], [0, 1, 2, 3]]
    assert result.lengths.tolist() == [2, 4]


def test_short_requests_and_invalid_inputs():
    model = tiny()
    ids = torch.tensor([[1, 3]])
    for n in (0, 1):
        out = speculative_generate(model, model, ids, n)
        assert out.proposed.item() == 0 and out.acceptance_rate == 0.
        assert out.target_calls.item() == n
        torch.testing.assert_close(out.sequences, model.generate(ids, n, temperature=0.))
    for options in ({"temperature": -1.}, {"eos_token_id": 17}, {"draft_tokens": 0}, {"fallback_after": 0}):
        with pytest.raises(ValueError):
            speculative_generate(model, model, ids, 8, **options)
    with pytest.raises(ValueError, match="vocabulary"):
        speculative_generate(model, tiny(vocab=16), ids, 8)


@pytest.mark.parametrize("device", DEVICES)
def test_poor_draft_falls_back_per_row_without_replaying_each_rejection(device):
    # Both models have zero logits apart from one fixed positive bias.
    # Use a local head so the disagreement holds for every possible prefix.
    def constant(index):
        model = tiny().to(device).eval()
        model.output = nn.Linear(16, 17, device=device)
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.zero_()
            model.output.bias[index] = 1.
        return model

    target, draft = constant(7), constant(4)
    prompt = torch.tensor([[1, 2]], device=device)
    adaptive = speculative_generate(target, draft, prompt, 12, draft_tokens=4, fallback_after=2)
    fixed = speculative_generate(target, draft, prompt, 12, draft_tokens=4, fallback_after=None)
    assert adaptive.corrections.item() == 2 and adaptive.target_calls.item() == 12
    assert fixed.corrections.item() == 11 and fixed.target_calls.item() > 12
    assert adaptive.proposed.item() < fixed.proposed.item()
    torch.testing.assert_close(adaptive.sequences, fixed.sequences)
    assert adaptive.sequences[0, 2:].eq(7).all()
