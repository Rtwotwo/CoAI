"""Mixed grids, temporal masking, prompt alignment and gradient isolation."""

import pytest
import torch

from coai.models.computer_vision.moonvit import MoonViTConfig, MoonViTModel


def model():
    return MoonViTModel(MoonViTConfig(
        dim=32, heads=2, layers=2, patch_size=2, merge_size=2,
        output_dim=12, hidden_dim=48, position_grid=4,
    )).eval()


@pytest.mark.parametrize("limit", [None, 1, 2])
def test_mixed_batch_matches_independent_grids(limit):
    encoder = model()
    rows = [
        torch.randn(3, 3, 8, 12, requires_grad=True),
        torch.randn(3, 8, 8, requires_grad=True),
        torch.randn(3, 8, 12, requires_grad=True),
        torch.randn(2, 3, 8, 12, requires_grad=True),
    ]
    masks = [torch.tensor([True, False, True]), None, None, None]
    result = encoder.encode_variable(rows, masks, max_batch_size=limit)
    assert result.grid_sizes == ((2, 3), (2, 2), (2, 3), (2, 3))
    assert result.as_grid(1).shape == (2, 2, 12)
    assert result.attention_mask.sum(1).tolist() == [6, 4, 6, 6]
    assert not result.tokens[~result.attention_mask].count_nonzero()
    for i, sequence in enumerate(result.unpad()):
        with torch.no_grad():
            single = rows[i] if masks[i] is None else rows[i][masks[i]]
            torch.testing.assert_close(sequence, encoder(single.unsqueeze(0))[0])

    prompts = torch.randn(4, 12, 12, requires_grad=True)
    positions = torch.zeros(4, 12, dtype=torch.bool)
    positions[:, ::2] = result.attention_mask
    combined = result.splice(prompts, positions)
    torch.testing.assert_close(combined[positions], result.tokens[result.attention_mask])
    torch.testing.assert_close(combined[~positions], prompts[~positions])
    combined.square().mean().backward()
    assert all(item.grad.abs().sum() > 0 for item in rows)
    assert not rows[0].grad[1].count_nonzero()
    assert not prompts.grad[positions].count_nonzero()
    assert prompts.grad[~positions].abs().sum() > 0


def test_prompt_counts_must_match_each_row():
    encoder = model()
    result = encoder.encode_variable([torch.randn(3, 4, 4), torch.randn(3, 4, 8)])
    wrong = torch.tensor([[True, True], [True, False]])
    with pytest.raises(ValueError, match="own visual token count"):
        result.splice(torch.randn(2, 2, 12), wrong)


def test_invalid_mixed_inputs():
    encoder = model()
    image = torch.randn(3, 8, 8)
    for items, masks in [
        ([], None), ([image], []), ([image], [torch.tensor([False])]),
        ([image], [torch.ones(1)]), ([image, image.double()], None),
        ([image[:, :, :-1]], None), ([image[0]], None),
    ]:
        with pytest.raises(ValueError):
            encoder.encode_variable(items, masks)
    with pytest.raises(ValueError):
        encoder.encode_variable([image], max_batch_size=0)
