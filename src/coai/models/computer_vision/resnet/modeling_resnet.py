"""Convolutional residual features and image classifiers."""
# Residual networks reference: https://arxiv.org/abs/1512.03385

from copy import deepcopy
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional

if __package__.startswith("coai.models."):
    from ....native_modeling import NativeModel as PreTrainedModel
else:
    from ._standalone import (
        NativeModel as PreTrainedModel,
    )
from .configuration_resnet import ResNetConfig


class ResidualUnit(nn.Module):
    """Two-convolution residual block with projection on resolution changes."""

    def __init__(self, channels: int, width: int, stride: int, *, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, width, 3, stride, dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, bias=False), nn.BatchNorm2d(width),
        )
        self.skip = nn.Identity() if channels == width and stride == 1 else nn.Sequential(
            nn.Conv2d(channels, width, 1, stride, bias=False), nn.BatchNorm2d(width)
        )

    def forward(self, inputs: Tensor) -> Tensor:
        return functional.relu(self.skip(inputs) + self.body(inputs))


class BottleneckUnit(nn.Module):
    """Three-projection residual path used by ResNet-50 and larger networks.

    Downsampling takes place in the grouped spatial convolution. The final
    pointwise projection restores four times the stage width. A separate
    shortcut projection matches either channel or spatial changes.
    """

    expansion = 4

    def __init__(
        self,
        channels: int,
        width: int,
        stride: int,
        *,
        groups: int = 1,
        base_width: int = 64,
        dilation: int = 1,
    ):
        super().__init__()
        inner = int(width * (base_width / 64.)) * groups
        if inner < 1:
            raise ValueError("A bottleneck needs at least one spatial channel")
        outputs = width * self.expansion
        self.body = nn.Sequential(
            nn.Conv2d(channels, inner, 1, bias=False),
            nn.BatchNorm2d(inner),
            nn.ReLU(),
            nn.Conv2d(
                inner, inner, kernel_size=3, stride=stride, padding=dilation,
                groups=groups, dilation=dilation, bias=False,
            ),
            nn.BatchNorm2d(inner),
            nn.ReLU(),
            nn.Conv2d(inner, outputs, 1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        self.skip = nn.Identity()
        if channels != outputs or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(channels, outputs, 1, stride, bias=False),
                nn.BatchNorm2d(outputs),
            )

    def forward(self, inputs: Tensor) -> Tensor:
        return functional.relu(self.skip(inputs) + self.body(inputs))


class ResNetFeatures(NamedTuple):
    """Selected spatial maps, their nominal input strides and pooled features."""

    maps: tuple[Tensor, ...]
    strides: tuple[int, ...]
    pooled: Tensor


def fold_batch_norm(conv: nn.Conv2d, norm: nn.BatchNorm2d) -> nn.Conv2d:
    """Combine a convolution and fixed inference normalization analytically.

    For each output channel, multiply the kernel by gamma / sqrt(var + eps)
    and shift the convolution bias by the corresponding running mean. The
    resulting convolution is frozen for use in an inference-only copy.
    """
    if conv.training or norm.training:
        raise ValueError("Batch normalization can only be folded in evaluation mode")
    if norm.running_var is None or norm.running_mean is None:
        raise ValueError("Running statistics are required for inference folding")
    if conv.out_channels != norm.num_features:
        raise ValueError("The convolution and normalization widths disagree")
    fused = deepcopy(conv)
    dtype = torch.float64 if conv.weight.dtype == torch.float64 else torch.float32
    variance = norm.running_var.to(dtype)
    mean = norm.running_mean.to(dtype)
    scale = torch.rsqrt(variance + norm.eps)
    if norm.affine:
        scale = scale * norm.weight.to(dtype)
    bias = torch.zeros_like(mean) if conv.bias is None else conv.bias.to(dtype)
    bias = (bias - mean) * scale
    if norm.affine:
        bias = bias + norm.bias.to(dtype)
    weights = conv.weight.to(dtype) * scale[:, None, None, None]
    fused.weight = nn.Parameter(weights.to(conv.weight.dtype), requires_grad=False)
    fused.bias = nn.Parameter(bias.to(conv.weight.dtype), requires_grad=False)
    return fused


class ResNetModel(PreTrainedModel):
    """Convolutional encoder with flat weight names and explicit stage boundaries.

    Basic blocks keep the original CoAI parameter layout. Bottlenecks,
    widened spatial projections and grouped convolutions share the same
    stage builder. The maximum stride can be capped for dense prediction.
    """

    config_class = ResNetConfig

    def __init__(self, config: ResNetConfig):
        super().__init__(config)
        self.stem = nn.Sequential(
            nn.Conv2d(config.channels, config.width, 7, 2, 3, bias=False),
            nn.BatchNorm2d(config.width),
            nn.ReLU(),
            nn.MaxPool2d(3, 2, 1),
        )
        blocks = []
        ends = []
        strides = []
        widths = []
        current = config.width
        resolution = 4
        dilation = 1
        for stage, depth in enumerate(config.depths):
            width = config.width * 2 ** stage
            stride = 2 if stage else 1
            previous = dilation
            if resolution * stride > config.output_stride:
                dilation *= stride
                stride = 1
            resolution *= stride
            for index in range(depth):
                step = stride if index == 0 else 1
                rate = previous if index == 0 else dilation
                if config.block_type == "bottleneck":
                    block = BottleneckUnit(
                        current, width, step, groups=config.groups, base_width=config.base_width, dilation=rate,
                    )
                    current = width * BottleneckUnit.expansion
                else:
                    block = ResidualUnit(current, width, step, dilation=rate)
                    current = width
                blocks.append(block)
            ends.append(len(blocks) - 1)
            strides.append(resolution)
            widths.append(current)
        self.blocks = nn.Sequential(*blocks)
        self.stage_ends = tuple(ends)
        self.stage_strides = tuple(strides)
        self.stage_widths = tuple(widths)
        self.frozen_stages = -1
        self.is_fused = False
        self._initialize()

    def _initialize(self) -> None:
        """Use fan-out convolution initialization and optional identity residuals."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        if self.config.zero_init_residual:
            for block in self.blocks:
                nn.init.zeros_(block.body[-1].weight)

    def _frozen_modules(self):
        if self.frozen_stages >= 0:
            yield self.stem
        if self.frozen_stages > 0:
            for i in range(self.stage_ends[self.frozen_stages - 1] + 1):
                yield self.blocks[i]

    def freeze_stages(self, count: int = 0) -> None:
        """Freeze the stem and the first count stages, including BN statistics."""
        if type(count) is not int or not 0 <= count <= len(self.stage_ends):
            raise ValueError("Frozen stage count outside the encoder")
        if count < self.frozen_stages:
            raise ValueError("Explicitly restore frozen parameters before reducing the count")
        self.frozen_stages = count
        for component in self._frozen_modules():
            component.requires_grad_(False).eval()

    def train(self, mode: bool = True):
        """Keep previously frozen running statistics fixed across mode changes."""
        if mode and self.is_fused:
            raise RuntimeError("An inference-folded network cannot resume training")
        super().train(mode)
        for component in self._frozen_modules():
            component.eval()
        return self

    def _check_images(self, images: Tensor) -> None:
        if (images.ndim != 4 or images.size(1) != self.config.channels or not images.numel()
                or not images.is_floating_point()):
            raise ValueError("Expected floating images [batch,channels,height,width]")

    def inspect(self, images: Tensor, stages: tuple[int, ...] | None = None) -> ResNetFeatures:
        """Return arbitrary feature stages without attaching persistent hooks."""
        self._check_images(images)
        if stages is None:
            stages = tuple(range(len(self.stage_ends)))
        if (not stages or len(stages) != len(set(stages))
                or any(type(i) is not int or not 0 <= i < len(self.stage_ends) for i in stages)):
            raise ValueError("Expected unique zero-based stage indices")
        states = self.stem(images)
        selected = {}
        ends = {self.stage_ends[i]: i for i in stages}
        for index, block in enumerate(self.blocks):
            states = block(states)
            if index in ends:
                selected[ends[index]] = states
        return ResNetFeatures(
            tuple(selected[i] for i in stages),
            tuple(self.stage_strides[i] for i in stages),
            states.mean((-2, -1)),
        )

    def forward(self, images: Tensor) -> Tensor:
        """Return the final [batch,channels,height,width] activation map."""
        self._check_images(images)
        return self.blocks(self.stem(images))

    @torch.no_grad()
    def fuse_for_inference(self):
        """Return an independent deployment copy with fixed normalization folded."""
        if self.training:
            raise ValueError("Call eval() before folding the residual network")
        result = deepcopy(self).requires_grad_(False)
        for module in list(result.modules()):
            if not isinstance(module, nn.Sequential):
                continue
            for i in range(len(module) - 1):
                if isinstance(module[i], nn.Conv2d) and isinstance(module[i + 1], nn.BatchNorm2d):
                    module[i] = fold_batch_norm(module[i], module[i + 1])
                    module[i + 1] = nn.Identity()
        result.is_fused = True
        return result

    def save_pretrained(self, directory, **options) -> None:
        """Protect native archives from irreversible deployment transformations."""
        if self.is_fused:
            raise ValueError("Save the original network and fold after restoring it")
        super().save_pretrained(directory, **options)

    def _external_keys(self) -> dict[str, str]:
        """Map canonical torchvision stem, layer and classifier names to local tensors."""
        modules = {"conv1": "stem.0", "bn1": "stem.1"}
        if hasattr(self, "head"):
            modules["fc"] = "head"
        first = 0
        for stage, end in enumerate(self.stage_ends):
            for slot in range(first, end + 1):
                outside = f"layer{stage + 1}.{slot - first}"
                inside = f"blocks.{slot}"
                block = self.blocks[slot]
                paths = 3 if isinstance(block, BottleneckUnit) else 2
                for branch in range(paths):
                    modules[f"{outside}.conv{branch + 1}"] = f"{inside}.body.{branch * 3}"
                    modules[f"{outside}.bn{branch + 1}"] = f"{inside}.body.{branch * 3 + 1}"
                if isinstance(block.skip, nn.Sequential):
                    for component in range(2):
                        modules[f"{outside}.downsample.{component}"] = f"{inside}.skip.{component}"
            first = end + 1
        inverse = {local: external for external, local in modules.items()}
        translation = {}
        for key in self.state_dict():
            path, role = key.rsplit(".", 1)
            translation[f"{inverse[path]}.{role}"] = key
        return translation

    def torchvision_state_dict(self) -> dict[str, Tensor]:
        """Export an unfused model using the torchvision naming convention."""
        if self.is_fused:
            raise ValueError("Export the unfused checkpoint")
        state = self.state_dict()
        return {external: state[local] for external, local in self._external_keys().items()}

    @classmethod
    def from_torchvision_state_dict(cls, config: ResNetConfig, weights: dict[str, Tensor]):
        """Strictly restore a compatible state dictionary without importing torchvision."""
        model = cls(config)
        names = model._external_keys()
        missing = names.keys() - weights.keys()
        unknown = weights.keys() - names.keys()
        if missing or unknown:
            raise ValueError(f"Unexpected ResNet keys {sorted(unknown)}, missing {sorted(missing)}")
        model.load_state_dict({local: weights[external] for external, local in names.items()}, strict=True)
        return model.eval()


class ResNetForImageClassification(ResNetModel):
    """Apply a classifier after global spatial pooling."""

    def __init__(self, config: ResNetConfig):
        super().__init__(config)
        channels = self.stage_widths[-1]
        self.head = nn.Linear(channels, config.num_labels)

    def forward(self, images: Tensor) -> Tensor:
        return self.head(super().forward(images).mean((-2, -1)))

    def loss(self, images: Tensor, labels: Tensor, *, label_smoothing: float = 0.) -> Tensor:
        """Accept class indices or soft class distributions from image mixing."""
        return functional.cross_entropy(self(images).float(), labels, label_smoothing=label_smoothing)


class ResNet(ResNetForImageClassification):
    """Preserve the original constructor and parameter layout."""

    def __init__(self, classes: int | ResNetConfig, depths: tuple[int, ...] = (2, 2, 2, 2), width: int = 64):
        config = classes if isinstance(classes, ResNetConfig) else ResNetConfig(classes, depths, width)
        super().__init__(config)
