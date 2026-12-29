"""Geometry and exit policy for ByteDance's Ouro checkpoints.

https://huggingface.co/ByteDance/Ouro-1.4B/blob/main/config.json
https://huggingface.co/ByteDance/Ouro-2.6B/blob/main/config.json
"""

from dataclasses import dataclass

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class OuroConfig(RotaryDecoderConfig):
    """Count physical layers separately from the number of stack visits."""

    model_type = "ouro"
    supports_window = True
    per_layer_window = True

    vocab_size: int = 128
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    max_position_embeddings: int = 65536
    rope_theta: float = 1_000_000.
    bos_token_id: int | None = 0
    eos_token_id: int | None = 0
    attention_backend: str = "sdpa"
    total_ut_steps: int = 4
    early_exit_step: int | None = None
    early_exit_threshold: float | None = 1.0

    def __post_init__(self):
        super().__post_init__()
        if type(self.total_ut_steps) is not int or self.total_ut_steps < 1:
            raise ValueError("total_ut_steps must be a positive integer")
        self.validate_exit(self.early_exit_step, self.early_exit_threshold)

    def validate_exit(self, step, threshold):
        if step is not None and (type(step) is not int or not 0 <= step < self.total_ut_steps):
            raise ValueError("Expected a zero-based exit step within total_ut_steps")
        if threshold is not None and (type(threshold) not in (float, int) or not 0 <= threshold <= 1):
            raise ValueError("Expected an exit threshold in [0, 1]")

    @classmethod
    def released(cls, size: str = "1.4B", *, thinking: bool = False):
        """Construct a published geometry without allocating any weights."""
        depths = {"1.4B": 24, "2.6B": 48}
        if size not in depths:
            raise ValueError("Expected 1.4B or 2.6B")
        return cls(vocab_size=49152, hidden_size=2048, intermediate_size=5632,
                   num_hidden_layers=depths[size], max_window_layers=depths[size],
                   num_attention_heads=16, head_dim=128,
                   bos_token_id=1 if thinking else 0, eos_token_id=2 if thinking else 0)

    @classmethod
    def from_dict(cls, values: dict):
        """Recognize the release's class names as metadata only."""
        options = dict(values)
        if options.get("auto_map") == {
            "AutoConfig": "configuration_ouro.OuroConfig",
            "AutoModel": "modeling_ouro.OuroModel",
            "AutoModelForCausalLM": "modeling_ouro.OuroForCausalLM",
        }:
            options.pop("auto_map")
        return super().from_dict(options)
