"""Execute each portable model from a copied family without a CoAI import."""

import importlib
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch

import coai


def fixtures():
    """Use small asymmetric geometries to exercise every modality on CPU."""
    text = dict(dim=24, heads=4, layers=2, hidden_dim=48)
    ids = torch.randint(1, 31, (2, 7))
    pixels = torch.randn(2, 3, 16, 16)
    yield "ijepa", coai.IJepaModel(coai.IJepaConfig(
        **text, patch_size=4, predictor_dim=12, predictor_heads=2, target_blocks=2,
    )), (pixels,)
    yield "dit", coai.DiTForImageGeneration(coai.DiTConfig(
        **text, patch_size=4, channels=3, steps=12,
    )), (pixels, torch.tensor([1, 7]))
    yield "bert", coai.BertForMaskedLM(coai.BertConfig(32, **text)), (ids,)
    yield "llada", coai.LLaDAForMaskedLM(coai.LLaDAConfig(32, 31, **text)), (ids,)
    yield "mamba2", coai.Mamba2ForCausalLM(coai.Mamba2Config(
        32, dim=24, heads=4, layers=2, state_dim=4,
    )), (ids,)
    yield "t5", coai.T5ForConditionalGeneration(coai.T5Config(
        32, dim=24, heads=4, hidden_dim=48, encoder_layers=1, decoder_layers=2,
    )), (ids, ids[:, :4])
    yield "encoder", coai.AutoModel.from_config(
        coai.EncoderConfig(**text, soft_experts=2),
    ), (torch.randn(2, 7, 24),)
    yield "resnet", coai.AutoModel.from_config(coai.ResNetConfig(width=8, depths=(1, 1))), (pixels,)
    yield "vit", coai.AutoModel.from_config(coai.ViTConfig(**text, image_size=16, patch_size=4)), (pixels,)
    yield "moonvit", coai.MoonViTModel(coai.MoonViTConfig(
        dim=32, heads=4, layers=2, patch_size=4, output_dim=32, hidden_dim=48,
    )), (pixels,)
    yield "vjepa", coai.VJEPAModel(coai.VJEPAConfig(
        dim=24, heads=3, layers=1, hidden_dim=48, predictor_dim=12, predictor_heads=2,
        predictor_layers=1, patch_size=4,
    )), (torch.randn(2, 4, 3, 16, 16),)
    yield "dreamer", coai.DreamerModel(coai.DreamerConfig(
        3, hidden_dim=16, deterministic_dim=16, categories=3, classes=4,
    )), (torch.randn(2, 6, 8), torch.randint(3, (2, 5)))


ISOLATED = """
import importlib
import sys
from pathlib import Path
import torch

torch.set_num_threads(1)
root = Path.cwd()
for case in sorted(root.iterdir()):
    if not case.is_dir():
        continue
    args, name, expected = torch.load(case / "case.pt", weights_only=True)
    sys.path.insert(0, str(case))
    family = importlib.import_module(case.name)
    sys.path.pop(0)
    assert Path(family.__file__).resolve().parent == case / case.name
    model = getattr(family, name).from_pretrained(case / "native")
    result = model(*args)
    if case.name == "dreamer":
        result = result.states.features
    torch.testing.assert_close(result, expected)
    result.square().mean().backward()
    assert any(p.grad is not None for p in model.parameters())
    if case.name == "mamba2":
        tokens = args[0]
        torch.testing.assert_close(model.generate(tokens, 3), model.generate(tokens, 3, use_cache=False))
    if case.name == "bert":
        model.attach_adapters(["attention.query"], rank=2)
        model.merge_adapters()
        torch.testing.assert_close(model(*args), expected)
    assert "coai" not in sys.modules
"""


def test_copy_only_one_directory(tmp_path):
    for family, model, args in fixtures():
        case = tmp_path / family
        installed = Path(importlib.import_module("coai.models." + family).__file__).parent
        shutil.copytree(installed, case / family, ignore=shutil.ignore_patterns("__pycache__"))
        model.eval()
        model.save_pretrained(case / "native")
        with torch.no_grad():
            output = model(*args)
            if family == "dreamer":
                output = output.states.features
            torch.save((args, type(model).__name__, output), case / "case.pt")
    subprocess.run([sys.executable, "-I", "-c", ISOLATED], cwd=tmp_path, check=True)


def test_native_shards_and_aliases(tmp_path):
    pytest.importorskip("safetensors")
    for family, model, args in fixtures():
        directory = tmp_path / family
        model.eval().save_pretrained(directory, safe_serialization=True, max_shard_bytes=32768)
        assert model.inspect_pretrained(directory).compatible
        restored = type(model).from_pretrained(directory)
        torch.testing.assert_close(restored(*args), model(*args))
        assert model.num_parameters() == restored.num_parameters()
        assert model.memory_footprint() > 0
        groups = model.parameter_groups(0.01)
        parameters = [id(param) for group in groups for param in group["params"]]
        assert len(parameters) == len(set(parameters))


def test_adapter_round_trip_and_invalid_state():
    model = coai.BertForMaskedLM(coai.BertConfig(23, dim=16, hidden_dim=32, layers=1, heads=2)).eval()
    model.attach_adapters(["attention.query"], rank=2, method="dora")
    state = model.adapter_state_dict()
    broken = {name: value + 1 for name, value in state.items()}
    broken[next(reversed(broken))] = torch.tensor(float("nan"))
    with pytest.raises(ValueError):
        model.load_adapter_state_dict(broken)
    torch.testing.assert_close(model.adapter_state_dict(), state)
    model.load_adapter_state_dict(state)
    assert model.num_parameters(trainable_only=True) < model.num_parameters()
    assert model.merge_adapters()
    assert model.quantize_projections(["attention.query"], group_size=8)
    assert torch.isfinite(model(torch.randint(23, (2, 5)))).all()


def test_native_catalog_and_checkpoint_dtype(tmp_path):
    entries = coai.list_architectures(checkpoint_format="native_safetensors")
    assert {item.model_type for item in entries} == {net.config.model_type for _, net, _ in fixtures()}
    assert all("safetensors" not in item.checkpoint_formats for item in entries)
    model = coai.MoonViTModel(coai.MoonViTConfig(
        dim=8, heads=1, layers=1, hidden_dim=16, patch_size=2, output_dim=8,
    )).double()
    model.save_pretrained(tmp_path)
    restored = coai.AutoModel.from_pretrained(tmp_path)
    assert restored.patch.weight.dtype == torch.float64
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0., atol=0.)
