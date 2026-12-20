"""DeepSeek-V3 geometry for the Transformers 4.57.3 text decoder."""
# DeepSeek-V3 reference: https://arxiv.org/abs/2412.19437

from dataclasses import dataclass
import math

from ....nn.rotary_decoder import RotaryDecoderConfig


@dataclass(frozen=True)
class DeepseekV3Config(RotaryDecoderConfig):
    """Dimensions of the latent attention, dense prefix and sparse suffix.

    The rotary head width is independent of both content and value widths.
    Set q_lora_rank to None for a single query projection. Each routed group
    must contain enough experts to rank it by its two highest adjusted scores.
    Set mla_cache to "latent" to retain one normalized code and one rotary
    key per token. "latent_cuda" keeps this layout but performs cached
    reads with the native NVIDIA kernel. The default stores expanded K/V.
    The default geometry is large. Use the tiny example for CPU experiments.
    """

    model_type = "deepseek_v3"

    vocab_size: int = 129280
    hidden_size: int = 7168
    intermediate_size: int = 18432
    num_hidden_layers: int = 61
    num_attention_heads: int = 128
    max_position_embeddings: int = 4096
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1

    kv_lora_rank: int = 512
    q_lora_rank: int | None = 1536
    qk_rope_head_dim: int = 64
    qk_nope_head_dim: int = 128
    v_head_dim: int = 128
    rope_interleave: bool = True

    first_k_dense_replace: int = 3
    moe_intermediate_size: int = 2048
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    n_group: int = 8
    topk_group: int = 4
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 2.5
    mla_cache: str = "expanded"

    @property
    def qk_head_dim(self) -> int:
        """Total score width, including both content and positional channels."""
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def __post_init__(self):
        if self.head_dim is not None and self.head_dim != self.qk_rope_head_dim:
            raise ValueError("DeepSeek-V3 head_dim denotes only the rotary channels")
        object.__setattr__(self, "head_dim", self.qk_rope_head_dim)
        super().__post_init__()
        if self.mla_cache not in ("expanded", "latent", "latent_cuda"):
            raise ValueError("mla_cache must be expanded, latent or latent_cuda")
        if self.mla_cache == "latent_cuda" and type(self.kv_lora_rank) is int and (
            self.kv_lora_rank > 512 or self.kv_lora_rank + self.qk_rope_head_dim > 576
        ):
            raise ValueError("Native MLA supports rank <= 512 and packed width <= 576")
        sizes = (
            self.kv_lora_rank, self.qk_nope_head_dim, self.v_head_dim, self.moe_intermediate_size,
            self.n_shared_experts, self.n_routed_experts, self.n_group, self.topk_group, self.num_experts_per_tok,
        )
        if self.q_lora_rank is not None:
            sizes += (self.q_lora_rank,)
        if any(type(value) is not int or value <= 0 for value in sizes):
            raise ValueError("MLA ranks, expert counts and widths must be positive integers")
        if self.num_key_value_heads != self.num_attention_heads:
            raise ValueError("MLA expands one content key and value per query head")
        if type(self.first_k_dense_replace) is not int or self.first_k_dense_replace < 0:
            raise ValueError("Invalid dense layer count")
        if self.n_routed_experts % self.n_group or self.n_routed_experts // self.n_group < 2:
            raise ValueError("Groups require equal sizes and at least two routed experts")
        if self.topk_group > self.n_group:
            raise ValueError("Too many expert groups selected")
        if self.num_experts_per_tok > self.topk_group * (self.n_routed_experts // self.n_group):
            raise ValueError("Insufficient active experts in selected groups")
        if not 0 < self.routed_scaling_factor < math.inf:
            raise ValueError("Invalid routed contribution scale")
        if self.output_router_logits:
            raise ValueError("DeepSeek-V3 uses correction biases without a Mixtral auxiliary loss")

    def _validate_rope(self) -> None:
        settings = self.rope_scaling or {}
        if settings.get("rope_type", settings.get("type")) != "yarn":
            return super()._validate_rope()
        factor = settings.get("factor", 0.)
        if not 1 <= factor < math.inf or self.rope_theta <= 1:
            raise ValueError("YaRN requires a positive extension factor and base above one")
        original = settings.get("original_max_position_embeddings", self.max_position_embeddings)
        if type(original) is not int or original < 1:
            raise ValueError("Expected a positive original context size")
        slow, fast = settings.get("beta_slow", 1.), settings.get("beta_fast", 32.)
        # Kimi K2 publishes a single transition frequency for its YaRN ramp.
        if not (0 < slow < fast < math.inf or self.model_type == "kimi_k2" and slow == fast == 1.):
            raise ValueError("The YaRN transition bounds must be finite, positive and increasing")
        for key in ("mscale", "mscale_all_dim", "attention_factor"):
            if key in settings and not 0 <= settings[key] < math.inf:
                raise ValueError(f"Invalid YaRN coefficient {key}")
