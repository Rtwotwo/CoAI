"""Visibility and provenance checks for hybrid sequence models."""

import pytest
import torch

import coai
from coai.nn.attention import PreDiffAttention, clip_causal_mask, prediff_mask

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["eager", "sdpa", "online"])
def test_asymmetric_read_boundaries(device, backend):
    valid = torch.tensor([[False, True, True, True, True], [True, True, True, False, False]], device=device)
    lengths = torch.tensor([2, 1], device=device)
    queries = torch.zeros(2, 2, 5, 4, device=device)
    keys = torch.zeros_like(queries[:, :1])
    values = torch.arange(5., device=device)[None, None, :, None].expand_as(keys).contiguous()
    layer = PreDiffAttention(backend=backend)
    out = layer(queries, keys, values, lengths, valid=valid)
    expected = torch.tensor([[0., 1., 1.5, 2.5, 2.5], [0., 1., 1., 0., 0.]], device=device)
    torch.testing.assert_close(out, expected[:, None, :, None].expand_as(out))
    full = valid[:, None, :, None] & valid[:, None, None, :]
    assert torch.equal(prediff_mask(valid, lengths * 0), full)
    assert torch.equal(prediff_mask(valid, valid.sum(1)), full.tril())
    with pytest.raises(ValueError):
        prediff_mask(valid, lengths + 5)


@pytest.mark.parametrize("device", DEVICES)
def test_procedural_teacher_padding_masks_and_segment_boundaries(tmp_path, device):
    torch.manual_seed(12)
    cfg = coai.PJEPAConfig(input_dim=12, dim=16, heads=2, axis_dim=2, hidden_dim=24, layers=2)
    model = coai.AutoModelForPreTraining.from_config(cfg).to(device).train()
    features = torch.randn(2, 6, 3, 12, device=device, requires_grad=True)
    segment = torch.tensor([[0, 0, 0, 1, 1, 1], [-1, 2, 2, 3, 3, -1]], device=device)
    valid = segment >= 0
    mask = torch.tensor([[0, 1, 0, 0, 1, 0], [0, 1, 1, 0, 0, 0]], dtype=torch.bool, device=device)
    out = model(features, segment, valid=valid, mask=mask)
    torch.testing.assert_close(out.loss, (out.predictions[mask] - out.targets[mask]).abs().sum(-1).mean())
    out.loss.backward()
    assert features.grad[mask | ~valid].count_nonzero() == 0
    assert features.grad[valid & ~mask].abs().sum() > 0
    assert not model.teacher.training and all(p.grad is None for p in model.teacher.parameters())
    assert out.predictions[~valid].count_nonzero() == 0
    hidden = model.student(features, segment, valid=valid)
    later = features.detach().clone()
    later[:, 3:] = torch.randn_like(later[:, 3:])
    torch.testing.assert_close(hidden[:, :3], model.student(later, segment, valid=valid)[:, :3])
    later[:, 2] *= -1
    assert not torch.allclose(hidden[0, 0], model.student(later, segment, valid=valid)[0, 0])
    changed = features.detach().clone()
    changed[mask] += torch.randn_like(changed[mask])
    changed[~valid] = torch.nan
    torch.testing.assert_close(out.predictions, model(changed, segment, valid=valid, mask=mask).predictions)
    torch.optim.SGD(model.student.parameters(), lr=.01).step()
    model.update_teacher(0.)
    model.save_pretrained(tmp_path)
    loaded = coai.AutoModelForPreTraining.from_pretrained(tmp_path, device=device)
    actual = loaded(features, segment, valid=valid)
    torch.testing.assert_close(actual.targets, model.student(features, segment, valid=valid))
    assert (actual.mask & ~valid).sum() == 0
    with pytest.raises(ValueError):
        clip_causal_mask(valid, segment.flip(1))
    with pytest.raises(ValueError):
        model(features, segment, valid=valid, mask=valid)
