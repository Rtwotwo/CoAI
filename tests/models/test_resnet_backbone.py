"""ResNet stage geometry, frozen statistics and inference equivalence."""

import pytest
import torch

from coai import AutoModelForImageClassification, ResNetConfig
from coai.models.computer_vision.resnet import ResNetForImageClassification


@pytest.mark.parametrize("kind", ["basic", "bottleneck"])
@pytest.mark.parametrize("stride", [8, 32])
def test_features_external_layout_and_deployment(kind, stride, tmp_path):
    cfg = ResNetConfig(7, (1, 1, 1, 1), 8, block_type=kind, output_stride=stride)
    model = AutoModelForImageClassification.from_config(cfg)
    x = torch.randn(2, 3, 65, 47)
    model.loss(x, torch.tensor([2, 5])).backward()
    model.eval()
    features = model.inspect(x, stages=(0, 3))
    assert features.strides == (4, stride)
    assert features.maps[-1].size(-2) == (65 + stride - 1) // stride
    torch.testing.assert_close(model(x), model.head(features.pooled))
    weights = model.torchvision_state_dict()
    assert "layer3.0.bn2.running_var" in weights
    assert ("layer2.0.conv3.weight" in weights) == (kind == "bottleneck")
    restored = ResNetForImageClassification.from_torchvision_state_dict(cfg, weights)
    torch.testing.assert_close(restored(x), model(x))
    fused = model.fuse_for_inference()
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in fused.modules())
    torch.testing.assert_close(fused(x), model(x), atol=2e-5, rtol=3e-5)
    with pytest.raises(RuntimeError):
        fused.train()
    with pytest.raises(ValueError):
        fused.save_pretrained(tmp_path)
    model.save_pretrained(tmp_path)
    torch.testing.assert_close(AutoModelForImageClassification.from_pretrained(tmp_path)(x), model(x))


def test_frozen_stages_and_grouped_bottlenecks():
    config = ResNetConfig.for_depth(50, width=8, groups=2, base_width=32, num_labels=3)
    model = ResNetForImageClassification(config)
    model.freeze_stages(1)
    model.eval().train()
    assert not model.stem.training and not model.blocks[2].training
    assert model.blocks[3].training and model.blocks[3].body[3].groups == 2
    assert model(torch.randn(2, 3, 48, 48)).shape == (2, 3)
