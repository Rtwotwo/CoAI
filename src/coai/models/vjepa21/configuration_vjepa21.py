"""Dense image/video feature prediction and deep self-supervision settings."""
# V-JEPA 2.1 reference: https://arxiv.org/abs/2603.14482

from dataclasses import dataclass
import math

from ..vjepa import VJEPAConfig


@dataclass(frozen=True)
class VJEPA21Config(VJEPAConfig):
    """Choose intermediate targets with one-based indices into the encoder."""

    model_type = "coai_vjepa21"
    target_layers: tuple[int, ...] = ()
    context_weight: float = 0.5
    context_warmup: int = 0

    def __post_init__(self):
        super().__post_init__()
        taps = self.target_layers
        if taps and (tuple(sorted(set(taps))) != taps or taps[0] < 1 or taps[-1] != self.layers):
            raise ValueError("Choose increasing encoder levels ending at the final layer")
        if not 0 <= self.context_weight < math.inf or type(self.context_warmup) is not int or self.context_warmup < 0:
            raise ValueError("Invalid context loss coefficient or warmup")

    @property
    def taps(self):
        """Use at most four evenly distributed target depths by default."""
        n = min(4, self.layers)
        return self.target_layers or tuple((i + 1) * self.layers // n for i in range(n))

    @classmethod
    def from_dict(cls, values):
        options = dict(values)
        if "target_layers" in options:
            options["target_layers"] = tuple(options["target_layers"])
        return super().from_dict(options)
