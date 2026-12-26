"""Check CoAI against a trusted local copy of the V-JEPA 2-AC predictor.

Run this optional test with the Meta checkout root on PYTHONPATH.
https://github.com/facebookresearch/vjepa2/tree/204698b45b3712590f06245fbfba32d3be539812

The reference predictor operates on flat latent patches. Rebuild the two
training losses from its outputs without calling the CoAI rollout helper.
"""

import os

import pytest
import torch
from torch.nn import functional as F

from coai import VJEPA2ACConfig, VJEPA2ACModel


def _difference(left, right):
    torch.testing.assert_close(left, right, atol=2e-6, rtol=1e-5)
    return (left.detach() - right.detach()).abs().max().item()


@pytest.mark.parametrize("camera", (False, True))
def test_official_ac_predictor(camera):
    if os.environ.get("COAI_TEST_VJEPA2") != "1":
        pytest.skip("Set COAI_TEST_VJEPA2=1 and add the trusted Meta checkout to PYTHONPATH")
    from src.models.ac_predictor import vit_ac_predictor

    cfg = VJEPA2ACConfig(use_extrinsics=camera, grid_width=3 if camera else 2, auto_steps=3)
    torch.manual_seed(71)
    model = VJEPA2ACModel(cfg)
    torch.manual_seed(71)
    ref = vit_ac_predictor(
        img_size=(cfg.grid_height * 16, cfg.grid_width * 16), patch_size=16, num_frames=10,
        tubelet_size=2, embed_dim=cfg.dim, predictor_embed_dim=cfg.predictor_dim,
        depth=cfg.predictor_layers, num_heads=cfg.predictor_heads, action_embed_dim=cfg.action_dim,
        use_extrinsics=camera, is_frame_causal=True, use_rope=True,
    )
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, ref.state_dict()[key], rtol=0, atol=0)
    model.load_state_dict(ref.state_dict(), strict=True)
    features = torch.randn(2, 5, cfg.patches, cfg.dim)
    actions = torch.randn(2, 4, cfg.action_dim)
    states = torch.randn(2, 5, cfg.action_dim)
    poses = torch.randn(2, 5, cfg.action_dim - 1) if camera else None

    def norm(x):
        return F.layer_norm(x, (cfg.dim,))

    def predict(history):
        t = history.size(1)
        flat = ref(history.flatten(1, 2), actions[:, :t], states[:, :t],
                   extrinsics=poses[:, :t] if camera else None)
        return flat.reshape_as(history)

    truth = norm(features)
    raw = predict(truth[:, :-1])
    local = model.predict(truth[:, :-1], actions, states[:, :-1], poses[:, :-1] if camera else None)
    metrics = {"raw": _difference(local, raw)}
    forced = norm(raw)
    history = torch.cat((truth[:, :1], forced[:, :1]), dim=1)
    for _ in range(1, cfg.auto_steps):
        frame = norm(predict(history)[:, -1:])
        history = torch.cat((history, frame), dim=1)
    forecast = history[:, 1:]
    loss = F.l1_loss(forced, truth[:, 1:]) + F.l1_loss(forecast, truth[:, 1:1 + cfg.auto_steps])
    result = model(features, actions, states, poses)
    metrics["forced"] = _difference(result.predictions, forced)
    metrics["rollout"] = _difference(result.rollout_predictions, forecast)
    metrics["objective"] = _difference(result.loss, loss)
    result.loss.backward()
    loss.backward()
    errors = []
    for key, weight in model.named_parameters():
        external = ref.get_parameter(key)
        if not camera and key.startswith("extrinsics_encoder."):
            assert weight.grad is None and external.grad is None
        else:
            errors.append(_difference(weight.grad, external.grad))
    metrics["gradient"] = max(errors)
    print("camera", camera, metrics)
