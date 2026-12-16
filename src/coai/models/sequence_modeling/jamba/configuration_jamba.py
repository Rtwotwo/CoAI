"""Independent attention and expert schedules for a hybrid causal stack."""
# Jamba reference: https://arxiv.org/abs/2403.19887

from dataclasses import dataclass

from ...language.coai.configuration_coai import CoAIConfig, Mixer


@dataclass(frozen=True)
class JambaConfig(CoAIConfig):
    """Interleave Mamba-2 with GQA and place experts on a separate cycle.

    A fully specified patterns tuple overrides the attention schedule.
    All offsets use zero-based block indices. The first dense_layers blocks
    are exempt from expert routing regardless of the expert schedule.
    """

    model_type = "coai_jamba"

    patterns: tuple[Mixer, ...] = ()
    experts: int = 4
    active_experts: int = 2
    attention_interval: int = 4
    attention_offset: int = 1
    expert_interval: int = 2
    expert_offset: int = 1

    def __post_init__(self):
        for interval, offset in ((self.attention_interval, self.attention_offset),
                                 (self.expert_interval, self.expert_offset)):
            if type(interval) is not int or type(offset) is not int or not 0 <= offset < interval:
                raise ValueError("Use a positive period and a zero-based offset within the period")
        if not self.patterns:
            schedule = tuple(
                "dense" if i % self.attention_interval == self.attention_offset else "mamba2"
                for i in range(self.layers)
            )
            object.__setattr__(self, "patterns", schedule)
        super().__post_init__()

    def uses_experts(self, index: int) -> bool:
        return super().uses_experts(index) and index % self.expert_interval == self.expert_offset
