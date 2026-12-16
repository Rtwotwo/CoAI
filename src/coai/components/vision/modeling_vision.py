"""Vision and geometric feature encoders with explicit token layouts."""

import torch
from torch import Tensor, nn

from ...models.sequence_modeling.encoder import Encoder, EncoderConfig
from ...models.computer_vision.resnet import ResidualUnit, ResNet
from ...models.computer_vision.vit import PatchEmbedding, VisionTransformer


class PointEncoder(nn.Module):
    """Permutation-invariant point-cloud pooling with learned coordinate features."""

    def __init__(self, config: EncoderConfig, channels: int = 3):
        super().__init__()
        if channels < 3:
            raise ValueError("Expected at least three spatial coordinates")
        self.project = nn.Sequential(
            nn.Linear(channels, config.dim), nn.GELU(), nn.Linear(config.dim, config.dim)
        )
        self.encoder = Encoder(config)

    def forward(self, points: Tensor, valid: Tensor | None = None) -> Tensor:
        """Center XYZ over valid samples only; retain any additional features."""
        if valid is None:
            valid = torch.ones(points.shape[:2], device=points.device, dtype=torch.bool)
        if valid.dtype != torch.bool or valid.shape != points.shape[:2] or not valid.any(1).all():
            raise ValueError("Each cloud needs a valid point")
        weights = valid.unsqueeze(-1)
        count = weights.sum(1, keepdim=True)
        points = points.masked_fill(~weights, 0)
        coordinates = points[..., :3]
        centered = coordinates - coordinates.sum(1, keepdim=True) / count
        tokens = self.project(torch.cat((centered, points[..., 3:]), -1))
        return self.encoder(tokens, valid).sum(1) / count.squeeze(1)


class DINOLoss(nn.Module):
    """Cross-view self-distillation with teacher centering and sharpening."""

    def __init__(
        self, classes: int, student_temperature: float = 0.1,
        teacher_temperature: float = 0.04, momentum: float = 0.9,
    ):
        super().__init__()
        if min(student_temperature, teacher_temperature) <= 0 or not 0 <= momentum < 1:
            raise ValueError("Invalid centering or temperature")
        self.student_temperature = student_temperature
        self.teacher_temperature = teacher_temperature
        self.momentum = momentum
        self.register_buffer("center", torch.zeros(1, classes))

    def forward(self, student: Tensor, teacher: Tensor) -> Tensor:
        """Consume [views, batch, classes] logits with global views ordered first."""
        if student.ndim != 3 or teacher.ndim != 3 or teacher.shape[1:] != student.shape[1:]:
            raise ValueError("Mismatched student and teacher logits")
        if not 1 <= teacher.size(0) <= student.size(0) or student.size(0) < 2:
            raise ValueError("Need multiple crops with the teacher views first")
        predictions = (student.float() / self.student_temperature).log_softmax(-1)
        targets = ((teacher.detach().float() - self.center) / self.teacher_temperature).softmax(-1)
        terms = [
            -(target * prediction).sum(-1).mean()
            for source, target in enumerate(targets)
            for view, prediction in enumerate(predictions) if view != source
        ]
        if self.training:
            center = teacher.detach().mean((0, 1)).to(self.center)
            self.center.lerp_(center.unsqueeze(0), 1 - self.momentum)
        return torch.stack(terms).mean()


@torch.no_grad()
def update_teacher(student: nn.Module, teacher: nn.Module, momentum: float = 0.996) -> None:
    """Update matching teacher parameters after a successful student step."""
    if not 0 <= momentum <= 1:
        raise ValueError("Expected momentum in [0, 1]")
    source = dict(student.named_parameters())
    target = dict(teacher.named_parameters())
    if source.keys() != target.keys() or any(source[key].shape != target[key].shape for key in source):
        raise ValueError("Teacher and student must have matching parameter layouts")
    for name, parameter in target.items():
        parameter.lerp_(source[name].to(parameter), 1 - momentum)
