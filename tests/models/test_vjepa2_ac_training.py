"""Exercise V-JEPA 2-AC through the public registry and training harness."""

import pytest
import torch

import coai
from coai.models.jepa import JEPAHarness, JEPASettings


def _trainer(config):
    model = coai.AutoModelForWorldModeling.from_config(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    return JEPAHarness(model, optimizer, JEPASettings(total_updates=3, seed=111))


@pytest.mark.parametrize("camera", [False, True])
def test_vjepa2_ac_auto_restore_and_restart(camera, tmp_path):
    torch.manual_seed(83)
    config = coai.AutoConfig.for_model("coai_vjepa2_ac", use_extrinsics=camera, grid_width=3)
    assert isinstance(config, coai.VJEPA2ACConfig)
    trainer = _trainer(config)
    assert isinstance(trainer.model, coai.VJEPA2ACModel)
    batch = dict(
        latents=torch.randn(3, 5, config.patches, config.dim),
        actions=torch.randn(3, 4, config.action_dim),
        states=torch.randn(3, 5, config.action_dim),
    )
    if camera:
        batch["extrinsics"] = torch.randn(3, 5, config.action_dim - 1)
    first = trainer.step([{k: v[:1] for k, v in batch.items()}, {k: v[1:] for k, v in batch.items()}])
    assert first["update"] == 1 and first["momentum"] is None
    assert -1 <= first["cosine"] <= 1 and first["feature_std"] > 0
    trainer.model.save_pretrained(tmp_path)
    loaded = coai.AutoModel.from_pretrained(tmp_path)
    assert loaded.config == config
    torch.testing.assert_close(loaded(**batch), trainer.model(**batch))

    checkpoint = trainer.state_dict()
    second = trainer.step(batch)
    restarted = _trainer(config)
    restarted.load_state_dict(checkpoint)
    assert second == restarted.step(batch)
    for actual, expected in zip(restarted.model.parameters(), trainer.model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    with pytest.raises(ValueError):
        restarted.step([batch, dict(batch, actions=batch["actions"][:, :-1])])
    assert restarted.updates == 2
