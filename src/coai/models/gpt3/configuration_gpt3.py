"""A configurable reconstruction of the published GPT-3 decoder pattern."""
# GPT-3 reference: https://arxiv.org/abs/2005.14165

from dataclasses import dataclass

from ..gpt1 import GPT1Config


@dataclass(frozen=True)
class GPT3Config(GPT1Config):
    """Window width, tile size and first layer type are explicit research choices."""

    model_type = "coai_gpt3"
    max_positions: int = 2048
    window: int = 256
    block_size: int = 64
    local_first: bool = False
    dropout: float = 0.0
    attention_dropout: float = 0.0

    def __post_init__(self):
        super().__post_init__()
        if any(type(v) is not int or v < 1 for v in (self.window, self.block_size)):
            raise ValueError("Expected positive local window and tile lengths")

    def local(self, index: int) -> bool:
        return index % 2 == int(not self.local_first)

    @classmethod
    def original(cls):
        """Return the 175B paper dimensions only. Instantiation requires large-scale resources."""
        return cls(50257, dim=12288, heads=96, layers=96, hidden_dim=49152)
