"""Check denoising alignment, refinement budgets and protected token positions."""

import pytest
import torch
from torch.nn import functional as F

from coai import AutoModelForCausalLM, AutoModelForMaskedLM, LLaDAConfig


CONFIG = LLaDAConfig(19, 18, dim=24, heads=4, kv_heads=2, hidden_dim=32, layers=2)


def test_full_corruption_matches_unshifted_supervision_and_keeps_prompts(tmp_path):
    model = AutoModelForMaskedLM.from_config(CONFIG)
    ids = torch.tensor([[0, 2, 6, 7], [3, 4, 8, -1]])
    valid = ids >= 0
    eligible = torch.tensor([[False, True, True, True], [False, False, True, False]])
    result = model.training_objective(ids, eligible=eligible, valid=valid, probabilities=torch.ones(2))
    assert torch.equal(eligible, result.selected)
    assert torch.equal(result.corrupted, ids.masked_fill(eligible, 18))
    logits = model(result.corrupted, valid)
    expected = torch.stack([F.cross_entropy(logits[i, row], ids[i, row]) for i, row in enumerate(eligible)])
    torch.testing.assert_close(result.loss, expected.mean())
    result.loss.backward()
    assert model.embedding.weight.grad.abs().sum() > 0
    torch.testing.assert_close(logits[1, :3], model(result.corrupted[1:2, :3])[0])
    model.save_pretrained(tmp_path)
    restored = AutoModelForMaskedLM.from_pretrained(tmp_path)
    torch.testing.assert_close(restored(result.corrupted, valid), logits)
    with pytest.raises(ValueError):
        AutoModelForCausalLM.from_pretrained(tmp_path)


def test_zero_selection_has_differentiable_zero_loss():
    model = AutoModelForMaskedLM.from_config(CONFIG)
    result = model.training_objective(torch.ones(2, 4, dtype=torch.long), probabilities=torch.full((2,), 1e-12))
    assert result.loss.item() == 0 and not result.selected.any()
    result.loss.backward()
    assert not model.embedding.weight.grad.any()


@pytest.mark.parametrize("selection", ["confidence", "random"])
def test_refinement_irregular_holes_and_sampling(selection):
    model = AutoModelForMaskedLM.from_config(CONFIG)
    x = torch.tensor([[18, 0, 18, 18, 4, 18, 18], [3, 4, 1, 18, 2, 1, 2]])
    original = x.clone()
    options = dict(steps=2, block_size=3, guidance=0.5, selection=selection, temperature=0.7)
    remaining = x == 18
    for item in model.refine(x, generator=torch.Generator().manual_seed(9), **options):
        assert torch.is_grad_enabled()
        assert not (item.committed & ~remaining).any()
        assert torch.equal(item.tokens[~remaining], original[~remaining])
        remaining = remaining & ~item.committed
        original = item.tokens.clone()
    assert not remaining.any()
    assert torch.equal(model.infill(x, generator=torch.Generator().manual_seed(9), **options), original)
    assert (x == 18).sum() == 6
    with pytest.raises(ValueError):
        model.generate(x, 3)
    assert model.generate(x[:, 1:2], 5).shape == (2, 6)


def test_bidirectional_right_context_influences_earlier_predictions():
    model = AutoModelForMaskedLM.from_config(CONFIG)
    ids = torch.tensor([[1, 18, 2], [1, 18, 3]])
    prediction = model(ids)
    assert not torch.allclose(prediction[0, 1], prediction[1, 1])
