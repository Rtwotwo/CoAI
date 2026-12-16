"""Reference-layout encoder and predictor tests using local synthetic tensors."""

import pytest
import torch
from torch.nn import functional as F

import coai
from coai.components.jepa_checkpoint import load_meta_jepa
from coai.models.self_supervised.ijepa.modeling_ijepa import grid_positions
from coai.models.self_supervised.vjepa import diffuse_target_tokens, video_fourier_positions

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _fixture(video, device, count=2):
    base = dict(dim=16, hidden_dim=32, heads=2, layers=2, patch_size=4, predictor_layers=2,
                predictor_dim=16, predictor_heads=2, reference_vit=True)
    if video:
        cfg = coai.VJEPAConfig(**base, mask_tokens=count)
        x = torch.randn(2, 4, 3, 16, 16, device=device)
        grid = (2, 4, 4)
        positions = video_fourier_positions(grid, 16, x)[None]
    else:
        cfg = coai.IJepaConfig(**base, target_blocks=2)
        x = torch.randn(2, 3, 16, 16, device=device)
        grid = (4, 4)
        positions = grid_positions(4, 4, 16, x)[None]
    net = coai.AutoModelForPreTraining.from_config(cfg).to(device).eval()
    with torch.no_grad():
        for p in net.parameters():
            p.uniform_(-.3, .3)

    def encoder(model):
        state = {"pos_embed": positions}
        if video:
            state.update(model.encoder.state_dict())
            patch = model.patch
        else:
            state.update({"blocks." + k.replace(".attention.", ".attn."): v
                          for k, v in model.layers.state_dict().items()})
            state.update({"norm." + k: v for k, v in model.norm.state_dict().items()})
            patch = model.patch.projection
        state.update({"patch_embed.proj." + k: v for k, v in patch.state_dict().items()})
        return {"module.backbone." + k: v for k, v in state.items()}

    pred = {"predictor_pos_embed": positions}
    if video:
        modules = (net.project, net.predictor.blocks, net.predictor.norm, net.output)
        if count:
            pred.update({f"mask_tokens.{i}": t for i, t in enumerate(net.mask_token.split(1))})
    else:
        p = net.predictor
        modules = (p.input, p.layers, p.norm, p.output)
        pred["mask_token"] = p.mask_token
    for prefix, module in zip(("predictor_embed", "predictor_blocks", "predictor_norm", "predictor_proj"),
                              modules, strict=True):
        pred.update({prefix + "." + k.replace(".attention.", ".attn."): v for k, v in module.state_dict().items()})
    return cfg, x, grid, net, encoder(net.online), encoder(net.teacher), pred


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("video,count", [(False, 1), (True, 2), (True, 0)])
def test_meta_encoder_teacher_and_predictor_transfer(device, video, count, tmp_path):
    cfg, x, grid, net, online, teacher, pred = _fixture(video, device, count)
    loaded = load_meta_jepa(cfg, online, target_encoder=teacher, predictor=pred, grid=grid, device=device)
    torch.testing.assert_close(loaded.state_dict(), net.state_dict())
    assert all(not p.requires_grad for p in loaded.teacher.parameters())
    probe = load_meta_jepa(cfg, teacher, grid=grid, device=device)
    torch.testing.assert_close(probe(x), net.teacher(x))
    loaded.save_pretrained(tmp_path)
    restored = coai.AutoModelForPreTraining.from_pretrained(tmp_path, device=device)
    rng = torch.Generator(device=device)
    actual = restored(x, generator=rng.manual_seed(47))
    expected = net(x, generator=rng.manual_seed(47))
    torch.testing.assert_close(actual, expected)
    restored.train()
    loss = restored.multiblock(x, blocks=2, generator=rng).loss
    loss.backward()
    assert all(p.grad is None for p in restored.teacher.parameters())
    assert all(p.grad is not None and p.grad.isfinite().all() for p in restored.predictor.parameters())
    with pytest.raises(ValueError, match="both"):
        load_meta_jepa(cfg, online, target_encoder=teacher, grid=grid)
    with pytest.raises(ValueError, match="position"):
        load_meta_jepa(cfg, {**online, "module.backbone.pos_embed": torch.zeros_like(pred["predictor_pos_embed"])},
                       grid=grid)


def test_video_attention_matches_explicit_projection_and_independent_masks():
    cfg, x, grid, net, *_ = _fixture(True, "cpu")
    z = torch.randn(2, 9, cfg.dim)
    block = net.online.encoder.blocks[0]
    q, k, v = block.attn.qkv(z).reshape(2, 9, 3, 2, 8).permute(2, 0, 3, 1, 4)
    scores = ((q @ k.transpose(-1, -2)) / 8**.5).softmax(-1)
    expected = block.attn.proj((scores @ v).transpose(1, 2).reshape_as(z))
    torch.testing.assert_close(block.attn(z), expected)
    pos = video_fourier_positions(grid, 16, x)
    torch.testing.assert_close(pos[0, 8:], pos[16, 8:])
    assert not torch.equal(pos[0, :8], pos[16, :8])
    assert video_fourier_positions(grid, 14, x, uniform_power=True).shape == (32, 14)
    loss = net.multiscale_loss(x, [dict(blocks=1), dict(blocks=2)])
    loss.backward()
    assert (net.mask_token.grad.flatten(1).norm(dim=1) > 0).all()


def test_noisy_predictor_conditional_moments():
    z = torch.randn(2, 4, 16)
    noise = torch.randn_like(z)
    actual = diffuse_target_tokens(z, steps=2, time=torch.tensor([0, 1]), noise=noise)
    alpha = torch.tensor([.5, .125]).view(2, 1, 1)
    expected = alpha.sqrt() * F.layer_norm(z, (16,)) + (1 - alpha).sqrt() * noise
    torch.testing.assert_close(actual, expected)
