"""Training equivalence for the two teacher-free action-conditioned families."""

import pytest
import torch

import coai
from coai.harness import JEPAHarness, JEPASettings


@pytest.mark.parametrize("family", ["lewm", "lewam"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_world_harness_population_resume_and_failure(family, device):
    if family == "lewm":
        config = coai.LeWMConfig(dim=12, encoder_heads=3, encoder_layers=1, predictor_layers=1,
                                 predictor_dim=16, predictor_heads=2, image_size=16, patch_size=4,
                                 projection_dim=32, projections=8, dropout=0.2)
        batch = dict(frames=torch.randn(3, 4, 3, 16, 16), actions=torch.randn(3, 3, 2))
    else:
        config = coai.LeWAMConfig(dim=16, stem_width=4, keypoints=4, heads=2, layers=2,
                                  time_dim=8, condition_dim=16, projections=8, dropout=0.2)
        batch = dict(history=torch.randn(3, 2, 3, 64, 64), target=torch.randn(3, 3, 64, 64),
                     actions=torch.randn(3, 10, 2))
    batch = {k: v.to(device) for k, v in batch.items()}

    def make():
        model = coai.AutoModelForWorldModeling.from_config(config).to(device)
        return JEPAHarness(model, torch.optim.AdamW(model.parameters()), JEPASettings(3))

    trainer = make()
    trainer.step(batch)
    state = trainer.state_dict()
    replica = make()
    replica.load_state_dict(state)
    random_state = torch.get_rng_state()
    expected = trainer.step(batch)
    assert torch.equal(random_state, torch.get_rng_state())
    split = [{k: v[part] for k, v in batch.items()} for part in (slice(0, 1), slice(1, 3))]
    assert replica.step(split) == pytest.approx(expected, abs=1e-5)
    for a, b in zip(trainer.model.parameters(), replica.model.parameters(), strict=True):
        torch.testing.assert_close(a, b)
    before = trainer.state_dict()
    invalid = {**batch, "actions": torch.full_like(batch["actions"], torch.nan)}
    with pytest.raises(FloatingPointError):
        trainer.step(invalid)
    assert torch.equal(before["random"], trainer.generator.get_state())
    torch.testing.assert_close(before["model"], trainer.model.state_dict(), atol=0, rtol=0)
