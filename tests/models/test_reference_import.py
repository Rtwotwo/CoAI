"""Exercise the same import paths as the optional large-checkpoint checks."""

import pytest
import torch

from coai.components.transformers_checkpoint import gpt1_from_transformers, ijepa_from_transformers
from coai.models.language.gpt1 import GPT1Config, GPT1Model
from coai.models.self_supervised.ijepa import IJepaConfig, IJepaModel
from coai.models.self_supervised.ijepa.modeling_ijepa import grid_positions


def test_legacy_gpt_causal_masks_and_shared_storage():
    cfg = GPT1Config(67, dim=32, heads=4, layers=2, hidden_dim=64, max_positions=18)
    source = GPT1Model(cfg).eval()
    tensors = source.state_dict()
    model = gpt1_from_transformers(cfg, tensors)
    assert model.tokens_embed.weight.data_ptr() == source.tokens_embed.weight.data_ptr()
    for i in range(cfg.layers):
        tensors[f"h.{i}.attn.bias"] = torch.ones(1, 1, 18, 18).tril()
    ids = torch.randint(67, (3, 13))
    torch.testing.assert_close(gpt1_from_transformers(cfg, tensors)(ids), source(ids))
    tensors["h.1.attn.bias"][0, 0, 0, 17] = 1
    with pytest.raises(ValueError, match="causal"):
        gpt1_from_transformers(cfg, tensors)
    del tensors["h.1.attn.bias"]
    with pytest.raises(ValueError, match="causal"):
        gpt1_from_transformers(cfg, tensors)


def test_rectangular_ijepa_import_and_malformed_projection():
    config = IJepaConfig(dim=32, heads=4, layers=2, hidden_dim=64, patch_size=4, reference_vit=True)
    original = IJepaModel(config).eval()
    x = torch.randn(3, 3, 12, 20)
    source = {"embeddings.position_embeddings": grid_positions(3, 5, 32, x)[None]}
    for layer, name in [(original.patch.projection, "embeddings.patch_embeddings.projection"),
                        (original.norm, "layernorm")]:
        source.update({name + "." + k: v for k, v in layer.state_dict().items()})
    for i, block in enumerate(original.layers):
        prefix = f"encoder.layer.{i}."
        for module, name in [(block.norm1, "layernorm_before"), (block.norm2, "layernorm_after"),
                             (block.attention.proj, "attention.output.dense"),
                             (block.mlp.fc1, "intermediate.dense"), (block.mlp.fc2, "output.dense")]:
            source.update({prefix + name + "." + k: v for k, v in module.state_dict().items()})
        for key, value in block.attention.qkv.state_dict().items():
            for name, tensor in zip(("query", "key", "value"), value.chunk(3, 0)):
                source[prefix + "attention.attention." + name + "." + key] = tensor
    result = ijepa_from_transformers(config, source, grid=(3, 5))
    torch.testing.assert_close(result(x), original(x), rtol=0, atol=0)
    with pytest.raises(ValueError, match="position"):
        ijepa_from_transformers(config, source, grid=(5, 3))
    with pytest.raises(ValueError, match="Unexpected"):
        ijepa_from_transformers(config, dict(source, extra=x), grid=(3, 5))
    key = "encoder.layer.1.attention.attention.query.weight"
    with pytest.raises(ValueError, match="QKV"):
        ijepa_from_transformers(config, {**source, key: source[key][:-1]}, grid=(3, 5))
    del source[key]
    with pytest.raises(ValueError, match="Missing"):
        ijepa_from_transformers(config, source, grid=(3, 5))


@pytest.mark.parametrize("family", ["gpt", "image", "video"])
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="Requires CUDA")
def test_model_normalization_forward_and_training_gradients(family):
    from copy import deepcopy

    from coai.kernels import enable_cuda_layer_norm
    from coai.models.self_supervised.ijepa import IJepaForPreTraining
    from coai.models.self_supervised.vjepa import VJEPAConfig, VJEPAForPreTraining

    torch.manual_seed(199)
    shape = dict(dim=64, heads=4, layers=2, hidden_dim=128, patch_size=4, reference_vit=True,
                 predictor_dim=32, predictor_heads=4, predictor_layers=2)
    if family == "image":
        base = IJepaForPreTraining(IJepaConfig(**shape)).cuda()
        batch = torch.randn(2, 3, 32, 32, device="cuda")
    elif family == "video":
        base = VJEPAForPreTraining(VJEPAConfig(**shape)).cuda()
        batch = torch.randn(2, 4, 3, 32, 32, device="cuda")
    else:
        base = GPT1Model(GPT1Config(89, dim=64, heads=4, layers=2, hidden_dim=128,
                                    dropout=0., attention_dropout=0.)).cuda()
        batch = torch.randint(89, (2, 17), device="cuda")
    fast = deepcopy(base)
    assert enable_cuda_layer_norm(fast) > 0

    def run(model):
        if family == "gpt":
            value = model(batch).sin().mean()
        else:
            generator = torch.Generator(device="cuda").manual_seed(812)
            value = model.multiblock(batch, generator=generator, blocks=2).loss
        value.backward()
        return value

    torch.testing.assert_close(run(fast), run(base), atol=1e-5, rtol=1e-5)
    for (name, p), (other, q) in zip(base.named_parameters(), fast.named_parameters(), strict=True):
        assert name == other
        if name.startswith("teacher."):
            assert p.grad is q.grad is None
        else:
            assert p.grad is not None, name
            torch.testing.assert_close(p.grad, q.grad, atol=1e-5, rtol=1e-4)


def test_published_video_positions_are_preserved_and_grid_checked(tmp_path):
    from coai.components.jepa_checkpoint import load_meta_jepa
    from coai.models.self_supervised.vjepa import VJEPAConfig, VJEPAForPreTraining

    grid = (2, 3, 4)
    cfg = VJEPAConfig(dim=32, layers=1, heads=4, hidden_dim=64, predictor_dim=16, predictor_heads=4,
                      predictor_layers=1, reference_vit=True, fixed_grid=grid, uniform_power=True, mask_tokens=2)
    model = VJEPAForPreTraining(cfg).eval()
    with torch.no_grad():
        model.teacher.position_table[0, 0] += 6.7e-5
        model.predictor_positions[0, 0] -= 1e-6

    def encoder(module):
        data = {"module.backbone.pos_embed": module.position_table[None]}
        data.update({"module.backbone.patch_embed.proj." + k: v for k, v in module.patch.state_dict().items()})
        data.update({"module.backbone." + k: v for k, v in module.encoder.state_dict().items()})
        return data

    pred = {"predictor_pos_embed": model.predictor_positions[None]}
    for i, token in enumerate(model.mask_token):
        pred[f"mask_tokens.{i}"] = token[None]
    for name, layer in [("embed", model.project), ("proj", model.output),
                        ("blocks", model.predictor.blocks), ("norm", model.predictor.norm)]:
        pred.update({"predictor_" + name + "." + k: v for k, v in layer.state_dict().items()})
    teacher = encoder(model.teacher)
    loaded = load_meta_jepa(cfg, encoder(model.online), grid=grid, target_encoder=teacher, predictor=pred)
    torch.testing.assert_close(model.state_dict(), loaded.state_dict(), rtol=0, atol=0)
    loaded.save_pretrained(tmp_path)
    restored = VJEPAForPreTraining.from_pretrained(tmp_path)
    assert restored.config.fixed_grid == grid
    torch.testing.assert_close(restored.state_dict(), loaded.state_dict(), rtol=0, atol=0)
    with pytest.raises(ValueError, match="grid"):
        restored.online(torch.randn(1, 4, 3, 32, 24))
    restored.update_teacher(0.)
    torch.testing.assert_close(restored.teacher.position_table, restored.online.position_table, rtol=0, atol=0)
    teacher["module.backbone.pos_embed"] = teacher["module.backbone.pos_embed"] + .001
    with pytest.raises(ValueError, match="position"):
        load_meta_jepa(cfg, encoder(model.online), grid=grid, target_encoder=teacher, predictor=pred)
    assert "fixed_grid" not in VJEPAConfig().to_dict()
