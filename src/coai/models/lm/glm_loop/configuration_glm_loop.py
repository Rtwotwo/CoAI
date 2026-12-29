"""Native text-only GLM Loop geometry.

The public text_config counts physical layers, including the loop once.
https://huggingface.co/zai-org/GLM-5.4/raw/main/config.json
https://github.com/vllm-project/vllm/pull/77220
"""

from dataclasses import dataclass, fields

from ..deepseek_v3 import DeepseekV3Config


@dataclass(frozen=True)
class GlmLoopConfig(DeepseekV3Config):
    """Tiny CPU defaults. Repeated visits share a block and have distinct KV slots.

    The hybrid policy reads both the original sparse memory and a later
    visit's local window. The independent policy is a research ablation.
    """

    model_type = "coai_glm_loop"

    vocab_size: int = 128
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int | None = None
    num_attention_heads: int = 2
    max_position_embeddings: int = 256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 8_000_000.0
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    pad_token_id: int | None = 0

    loop_prelude_layers: int = 1
    loop_layers: int = 2
    loop_cycles: int = 2
    loop_coda_layers: int = 1
    loop_swa_window: int = 4
    loop_kv_mode: str = "hybrid"

    q_lora_rank: int = 16
    kv_lora_rank: int = 8
    qk_rope_head_dim: int = 4
    qk_nope_head_dim: int = 12
    v_head_dim: int = 16
    mla_cache: str = "latent"
    index_head_dim: int = 8
    index_n_heads: int = 2
    index_topk: int = 3
    indexer_rope_interleave: bool = True
    indexer_types: tuple[str, ...] | None = None

    first_k_dense_replace: int = 1
    mlp_layer_types: tuple[str, ...] | None = None
    moe_intermediate_size: int = 16
    n_routed_experts: int = 4
    n_shared_experts: int = 1
    n_group: int = 1
    topk_group: int = 1
    num_experts_per_tok: int = 2

    @property
    def visit_order(self) -> tuple[int, ...]:
        """Map each logical KV slot to its physical layer."""
        start = self.loop_prelude_layers
        stop = start + self.loop_layers
        return tuple(range(start)) + tuple(range(start, stop)) * self.loop_cycles + tuple(range(stop, self.layers))

    @property
    def effective_num_hidden_layers(self) -> int:
        return self.layers + (self.loop_cycles - 1) * self.loop_layers

    def _validate_windows(self) -> None:
        # The loop window augments the sparse bank only on repeated visits.
        if self.sliding_window is not None or self.use_sliding_window:
            raise ValueError("Use loop_swa_window for the additional local bank")
        types = ("indexed_attention",) * self.layers
        if self.layer_types is not None and tuple(self.layer_types) != types:
            raise ValueError("Every physical layer needs indexed_attention")
        object.__setattr__(self, "layer_types", types)

    def __post_init__(self):
        positive = (self.loop_layers, self.loop_cycles, self.loop_swa_window, self.index_n_heads,
                    self.index_head_dim, self.index_topk, self.q_lora_rank)
        if any(type(n) is not int or n < 1 for n in positive):
            raise ValueError("Loop sizes, index dimensions and query rank must be positive integers")
        if any(type(n) is not int or n < 0 for n in (self.loop_prelude_layers, self.loop_coda_layers)):
            raise ValueError("Expected nonnegative prelude and coda lengths")
        start = self.loop_prelude_layers
        stop = start + self.loop_layers
        physical = stop + self.loop_coda_layers
        if self.num_hidden_layers is None:
            object.__setattr__(self, "num_hidden_layers", physical)
        if self.num_hidden_layers != physical:
            raise ValueError("num_hidden_layers must count each physical layer once")
        super().__post_init__()
        if self.first_k_dense_replace > start:
            raise ValueError("The dense prefix must fit in the prelude")
        mlps = tuple("dense" if i < self.first_k_dense_replace else "sparse" for i in range(physical))
        if self.mlp_layer_types is not None and tuple(self.mlp_layer_types) != mlps:
            raise ValueError("mlp_layer_types disagrees with the dense prefix")
        object.__setattr__(self, "mlp_layer_types", mlps)
        # Published schedule: full at 0, 1, 2, 6, 10, ..., 74. Give smaller
        # regions their own anchors at loop and coda entry by default.
        modes = self.indexer_types
        if modes is None:
            modes = tuple(
                "full" if i <= min(start, 2) or (i - start) % 4 == 0 or i == stop else "shared"
                for i in range(physical)
            )
        if len(modes) != physical or modes[0] != "full" or set(modes) - {"full", "shared"}:
            raise ValueError("Supply one full/shared indexer per physical layer, starting with full")
        object.__setattr__(self, "indexer_types", tuple(modes))
        if self.index_head_dim < self.qk_rope_head_dim:
            raise ValueError("Index heads must contain the rotary channels")
        if self.loop_kv_mode not in ("hybrid", "independent"):
            raise ValueError("loop_kv_mode must be hybrid or independent")
        if self.mla_cache != "latent" or self.attention_backend not in ("eager", "sdpa"):
            raise ValueError("Indexed MLA requires latent caching and eager or sdpa attention")
        if not self.rope_interleave or not self.indexer_rope_interleave or self.rope_scaling is not None:
            raise ValueError("Text positions require unscaled interleaved RoPE")
        if self.n_group != 1 or not self.norm_topk_prob:
            raise ValueError("GLM Loop uses one group with normalized sigmoid routing")

    @classmethod
    def from_dict(cls, values: dict):
        """Keep the native checkpoint schema distinct from multimodal GLM."""
        # CoAI's SafeTensors writer annotates native configs with class and dtype.
        metadata = {"model_type", "architectures", "dtype"}
        extra = set(values) - {field.name for field in fields(cls)} - metadata
        if extra:
            raise ValueError(f"Unexpected GLM Loop configuration fields: {sorted(extra)}")
        return super().from_dict(values)
