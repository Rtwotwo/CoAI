"""Qwen3.5 sparse text configuration.

https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/main/config.json
"""

from dataclasses import dataclass

from ..qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig


@dataclass(frozen=True)
class Qwen3_5MoeTextConfig(Qwen3_5TextConfig):
    """Published 35B-A3B routing geometry over the shared hybrid text stack."""

    model_type = "qwen3_5_moe_text"
    sparse = True
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    linear_num_value_heads: int = 32
    tie_word_embeddings: bool = False
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512

    # Preserve the Transformers 5.5.4 score contract for saved CoAI models.
    # Choose logits for a single softmax in the auxiliary objective.
    router_score_mode: str = "probabilities"
    router_token_chunk_size: int | None = None

    def __post_init__(self):
        if self.router_score_mode not in ("probabilities", "logits"):
            raise ValueError("router_score_mode must be probabilities or logits")
        sizes = (self.num_experts, self.num_experts_per_tok, self.moe_intermediate_size,
                 self.shared_expert_intermediate_size)
        if any(type(n) is not int or n < 1 for n in sizes):
            raise ValueError("Expert counts and widths must be positive integers")
        if self.num_local_experts not in (0, self.num_experts):
            raise ValueError("The shared registry and Qwen expert counts disagree")
        object.__setattr__(self, "num_local_experts", self.num_experts)
        super().__post_init__()
        if self.router_jitter_noise:
            raise ValueError("Qwen3.5 uses deterministic router logits")
