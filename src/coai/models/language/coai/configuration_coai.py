"""Configuration for the hybrid CoAI decoder family."""
# Transformer decoder baseline reference: https://arxiv.org/abs/1706.03762

from dataclasses import dataclass
from typing import Literal

from ....configuration_utils import PretrainedConfig
from ....nn.attention import Pattern, Route
from ....nn.functional import Backend
from ....nn.layers import Activation, YaRN
from ....nn.memory import NGramConfig
from ....nn.experts import RouterConfig
from ....nn.attention.linear import MemoryPattern
from ....nn.attention.linear.delta_rule import validate_chunk_batch

Mixer = Pattern | Route | MemoryPattern | Literal[
    "kimi_linear", "kimi_k3", "gated_mla", "qwen_gdn", "lightning",
    "csa2", "csa2_refine", "csa2_reuse",
    "mla", "mla_nope", "kda", "delta", "csa_reuse", "diff", "nsa", "ssm", "rwkv",
    "v4_csa", "v4_hca", "indexed_mla", "indexed_mla_reuse", "msa2", "mamba2",
]


@dataclass(frozen=True)
class CoAIConfig(PretrainedConfig):
    """Architecture parameters, independent of training and device placement.

    `patterns` cycles across independent decoder blocks. `attention_steps`
    controls tied attention updates inside a block, while `depth_steps`
    repeats the complete stack, including the feed-forward sublayers.
    """

    model_type = "coai"

    vocab_size: int
    dim: int = 256
    hidden_dim: int = 768
    layers: int = 4
    heads: int = 8
    kv_heads: int | None = None
    patterns: tuple[Mixer, ...] = ("dense",)
    latent_rank: int = 64
    top_k: int = 4
    window: int = 128
    block_size: int = 64
    sinks: int = 0
    stride: int = 16
    rotary_dim: int | None = None
    rope_base: float = 10000.0
    rope_scale: float = 1.0
    activation: Activation = "swiglu"
    experts: int = 1
    active_experts: int = 1
    shared_expert: bool = False
    attention_steps: int = 1
    depth_steps: int = 1
    tie_embeddings: bool = True
    backend: Backend = "sdpa"
    yarn: YaRN | None = None
    qk_norm: bool = False
    output_gate: bool = False
    delta_chunk_size: int = 0
    routing: RouterConfig = RouterConfig()
    dense_layers: int = 0
    expert_hidden_dim: int | None = None
    scan_chunk_size: int = 32
    state_dim: int = 16
    state_expansion: int = 2
    residual_streams: int = 1
    sinkhorn_iterations: int = 20
    ngram: NGramConfig | None = None
    dilation_rates: tuple[int, ...] = (1, 2, 4, 8)
    relative_buckets: int = 32
    relative_max_distance: int = 128
    gate_shared_expert: bool = False
    loop_mode: Literal["fixed", "gated", "mixture"] = "fixed"
    index_heads: int = 4
    index_pool_size: int = 2
    index_lookahead: int = 2
    output_groups: int = 1
    compression_rate: int = 4
    heavy_compression_rate: int = 128
    ssd_groups: int = 1
    ssd_kernel_size: int = 4
    linear_key_heads: int | None = None
    linear_key_dim: int | None = None
    linear_value_dim: int | None = None
    linear_kernel_size: int = 4
    delta_backend: Literal["torch", "cuda"] = "torch"
    candidate_blocks: int = 4
    candidate_block_size: int = 16
    delta_chunks_per_batch: int | None = None

    def uses_experts(self, index: int) -> bool:
        """Return whether the given zero-based block routes to sparse experts."""
        return self.experts > 1 and index >= self.dense_layers

    def __post_init__(self) -> None:
        validate_chunk_batch(self.delta_chunks_per_batch)
        if self.delta_backend not in ("torch", "cuda"):
            raise ValueError("Expected torch or cuda for the delta backend")
        if min(self.linear_kernel_size, self.candidate_blocks, self.candidate_block_size) < 1:
            raise ValueError("Expected positive linear convolution and CSA2 candidate dimensions")
        for size in (self.linear_key_heads, self.linear_key_dim, self.linear_value_dim):
            if size is not None and size < 1:
                raise ValueError("Linear dimensions must be positive")
        if self.linear_key_heads is not None and self.heads % self.linear_key_heads:
            raise ValueError("Linear key heads must divide the value head count")
        for role in ("csa2_refine", "csa2_reuse"):
            if role in self.patterns and (
                "csa2" not in self.patterns or self.patterns.index("csa2") > self.patterns.index(role)
                or self.attention_steps != 1
            ):
                raise ValueError("Shared CSA2 needs a preceding csa2 source and one attention step")
        if min(self.index_heads, self.index_pool_size, self.output_groups, self.compression_rate,
               self.heavy_compression_rate) < 1 or self.index_lookahead < 0:
            raise ValueError("Invalid index, compression or output grouping geometry")
        if "indexed_mla_reuse" in self.patterns and (
            "indexed_mla" not in self.patterns or self.attention_steps != 1
            or self.patterns.index("indexed_mla") > self.patterns.index("indexed_mla_reuse")
        ):
            raise ValueError("Index reuse requires an earlier indexed_mla and a single loop step")
        if self.loop_mode not in ("fixed", "gated", "mixture"):
            raise ValueError("Unknown attention loop mode")
        if self.loop_mode == "mixture" and self.attention_steps < 2:
            raise ValueError("Mixture loops require at least two attention steps")
        if self.gate_shared_expert and not self.shared_expert:
            raise ValueError("Enable shared_expert before gating it")
        if not self.dilation_rates or any(type(d) is not int or d < 1 for d in self.dilation_rates):
            raise ValueError("Dilation rates must be positive integers")
        if self.relative_buckets < 2 or self.relative_max_distance <= self.relative_buckets // 2:
            raise ValueError("Invalid relative position bucket geometry")
        if min(self.residual_streams, self.sinkhorn_iterations) < 1:
            raise ValueError("Residual streams and Sinkhorn iteration count must be positive")
        if not 0 <= self.dense_layers <= self.layers:
            raise ValueError("Invalid number of initial dense layers")
        if self.expert_hidden_dim is not None and self.expert_hidden_dim < 1:
            raise ValueError("Expert width must be positive")
        if min(self.heads, self.attention_steps, self.hidden_dim) < 1 or self.dim % self.heads:
            raise ValueError("Invalid head count, feed-forward width or attention depth")
        if self.backend not in ("eager", "online", "sdpa", "flash"):
            raise ValueError("Unknown attention backend")
        if not 1 <= self.active_experts <= self.experts or (self.shared_expert and self.experts == 1):
            raise ValueError("Invalid expert configuration")
        if min(self.vocab_size, self.dim, self.layers, self.depth_steps) < 1:
            raise ValueError("Vocabulary, width and depths must be positive")
        if not self.patterns or len(self.patterns) > self.layers:
            raise ValueError("Provide between one and layers attention patterns")
        if "csa_reuse" in self.patterns and (
            "csa" not in self.patterns or self.patterns.index("csa_reuse") < self.patterns.index("csa")
            or self.attention_steps != 1
        ):
            raise ValueError("CSA reuse needs an earlier CSA leader and attention_steps=1")


    @classmethod
    def from_dict(cls, values: dict) -> "CoAIConfig":
        """Restore typed nested settings and the immutable mixer schedule."""
        options = dict(values)
        for name, constructor in (("routing", RouterConfig), ("yarn", YaRN), ("ngram", NGramConfig)):
            if isinstance(options.get(name), dict):
                options[name] = constructor(**options[name])
        for name in ("patterns", "dilation_rates"):
            if name in options:
                options[name] = tuple(options[name])
        return super().from_dict(options)


DecoderConfig = CoAIConfig
