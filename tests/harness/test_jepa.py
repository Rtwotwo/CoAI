"""JEPA checkpoints preserve the sampling stream and teacher update clock."""

import pytest
import torch

import coai
from coai.harness import JEPAHarness, JEPASettings
from coai.optim import AdamW


@pytest.mark.parametrize("kind", ["image", "video"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_resume_and_microbatch_weighting(kind, device):
    args = dict(dim=24, heads=3, layers=1, hidden_dim=48, patch_size=4, predictor_dim=12,
                predictor_layers=1, predictor_heads=2)
    if kind == "image":
        cfg = coai.IJepaConfig(**args, target_blocks=2)
        inputs = torch.randn(3, 3, 16, 16, device=device)
    else:
        cfg = coai.VJEPAConfig(**args)
        inputs = torch.randn(3, 4, 3, 16, 16, device=device)

    def make():
        model = coai.AutoModelForPreTraining.from_config(cfg).to(device)
        opt = AdamW(model.parameters(), backend="cuda" if device == "cuda" else "torch")
        return JEPAHarness(model, opt, JEPASettings(4, start_momentum=0.8))

    first = make()
    metrics = first.step(inputs.split(2))
    assert metrics["momentum"] == 0.8 and metrics["feature_std"] > 0
    restored = make()
    restored.load_state_dict(first.state_dict())
    expected = restored.generator.get_state()
    with pytest.raises(FloatingPointError):
        restored.step([inputs[:1], inputs[1:] * torch.nan])
    assert torch.equal(expected, restored.generator.get_state())
    assert restored.updates == 1
    actual = restored.step(inputs)
    reference = first.step(inputs)
    assert actual["loss"] == pytest.approx(reference["loss"])
    torch.testing.assert_close(first.model.state_dict(), restored.model.state_dict(), atol=2e-5, rtol=1e-4)
