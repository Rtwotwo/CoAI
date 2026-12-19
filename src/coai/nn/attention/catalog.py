"""Independent registry of attention layers, visibility rules and recurrent reads.

Each row points to a local constructor. Parameters specific to an algorithm
are fixed in its preset. Forward signatures stay native so a projected
Q/K/V read cannot be confused with a trainable hidden-state projection.
References identify the method or family that motivated each implementation.
"""

from dataclasses import dataclass
import inspect

from torch import nn


@dataclass(frozen=True)
class AttentionSpec:
    """An immutable discovery record. Resolving it never allocates weights."""

    key: str
    group: str
    label: str
    symbol: str
    year: int
    source: str
    preset: tuple[tuple[str, object], ...] = ()

    @property
    def constructor(self) -> type[nn.Module]:
        """Resolve only a name declared by the built-in catalog."""
        from importlib import import_module

        return getattr(import_module(__package__), self.symbol)

    @property
    def required(self) -> tuple[str, ...]:
        """Constructor arguments that callers must supply for this variant."""
        settings = dict(self.preset)
        required = [name for name, arg in inspect.signature(self.constructor).parameters.items()
                    if arg.default is inspect.Parameter.empty and name not in settings
                    and arg.kind not in (arg.VAR_POSITIONAL, arg.VAR_KEYWORD)]
        if self.key == "gqa":
            required.append("kv_heads")
        return tuple(required)

    def build(self, **options) -> nn.Module:
        """Validate fixed options and materialize a layer with its native API."""
        for name, value in self.preset:
            if name in options and options[name] != value:
                raise ValueError(f"{self.key} requires {name}={value!r}")
            options[name] = value
        if self.group == "heads":
            heads = options.get("heads")
            if type(heads) is not int or heads <= 0:
                raise ValueError("Expected a positive query head count")
            kv = options.get("kv_heads", heads)
            if self.key == "mha" and kv != heads:
                raise ValueError("MHA requires one KV head per query head")
            if self.key == "gqa" and (type(kv) is not int or not 1 < kv < heads or heads % kv):
                raise ValueError("GQA requires a proper divisor 1 < kv_heads < heads")
        return self.constructor(**options)


def _spec(key, group, label, symbol, year, reference, **preset):
    source = reference if reference.startswith("https://") else "https://arxiv.org/abs/" + reference
    return AttentionSpec(key, group, label, symbol, year, source, tuple(preset.items()))


# The same projections can participate in different visibility schedules.
# Head sharing, cached append and depth recurrence are independent choices.
_ENTRIES = (
    _spec("additive", "scoring", "Additive", "AdditiveAttention", 2014, "1409.0473"),
    _spec("diff", "scoring", "Differential", "DifferentialAttention", 2024, "2410.05258"),
    _spec("mha", "heads", "MHA", "SelfAttention", 2017, "1706.03762"),
    _spec("mqa", "heads", "MQA", "SelfAttention", 2019, "1911.02150", kv_heads=1),
    _spec("gqa", "heads", "GQA", "SelfAttention", 2023, "2305.13245"),
    _spec("causal", "causal", "Causal self-attention", "CausalAttention", 2017, "1706.03762"),
    _spec("prefix", "causal", "Prefix LM", "PrefixLMAttention", 2019, "1905.03197"),
    _spec("packed", "causal", "Packed documents", "PackedCausalAttention", 2017, "1706.03762"),
    _spec("alibi", "causal", "ALiBi", "SelfAttention", 2021, "2108.12409", pattern="alibi"),
    _spec("bidirectional", "bidirectional", "Bidirectional encoder", "BidirectionalAttention", 2018, "1810.04805"),
    _spec("block_diffusion", "bidirectional", "Block diffusion", "BlockDiffusionAttention", 2025, "2503.09573"),
    _spec("prediff", "bidirectional", "PreDiff-LM mask", "PreDiffAttention", 2026, "2607.25157"),
    _spec("append", "autoregressive", "Projected KV append", "AutoregressiveAttention", 2017, "1706.03762"),
    _spec("autoregressive", "autoregressive", "Cached self-attention", "AutoregressiveSelfAttention", 2017, "1706.03762"),
    _spec("sink", "autoregressive", "Streaming sink window", "SinkWindowAttention", 2023, "2309.17453"),
    _spec("loop", "loop", "Tied-depth attention", "LoopAttention", 2018, "1807.03819"),
    _spec("gated_loop", "loop", "Gated recurrence over depth", "GatedLoopAttention", 2018, "1807.03819"),
    _spec("mixture_loop", "loop", "Mixture over depth", "MixtureLoopAttention", 2018, "1807.03819"),
    _spec("mla", "latent", "MLA", "LatentAttention", 2024, "2405.04434"),
    _spec("gated_mla", "latent", "Kimi gated MLA", "GatedLatentAttention", 2025, "2510.26692"),
    _spec("linear", "linear", "Linear", "LinearAttention", 2020, "2006.16236", mode="linear"),
    _spec("gla", "linear", "Gated linear", "LinearAttention", 2023, "2312.06635", mode="gla"),
    _spec("retention", "linear", "Multi-scale retention", "LinearAttention", 2023, "2307.08621", mode="retention"),
    _spec("delta", "linear", "Gated DeltaNet", "DeltaAttention", 2024, "2412.06464", channelwise=False),
    _spec("kda", "linear", "Channel-wise delta baseline", "DeltaAttention", 2025,
          "2510.26692", channelwise=True),
    _spec("lightning", "linear", "Lightning", "MiniMaxLightningAttention", 2025, "2501.08313"),
    _spec("kimi_linear", "linear", "Kimi Delta Attention", "KimiDeltaAttention", 2025, "2510.26692"),
    _spec("kimi_k3", "linear", "Kimi K3 bounded delta attention", "KimiDeltaAttention", 2026,
          "https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json",
          lower_bound=-5.0, full_rank_gate=True),
    _spec("qwen_gdn", "linear", "Qwen Gated DeltaNet", "QwenGatedDeltaNet", 2026,
          "https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py"),
    _spec("window", "sparse", "Sliding window", "SelfAttention", 2023, "2310.06825", pattern="window"),
    _spec("dilated", "sparse", "Dilated windows", "DilatedAttention", 2020, "2004.05150"),
    _spec("pyramid", "sparse", "Pyramid", "PyramidAttention", 2021, "2107.11906"),
    _spec("block_sparse", "sparse", "Block sparse", "BlockSparseAttention", 2019, "1904.10509"),
    _spec("routed", "sparse", "Routed windows", "RoutedAttention", 2025, "2502.11089"),
    _spec("nsa", "sparse", "Native sparse", "NativeSparseAttention", 2025, "2502.11089"),
    _spec("indexed_mla", "sparse", "DeepSeek indexed MLA", "IndexedLatentAttention", 2025,
          "https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp"),
    _spec("v4_csa", "sparse", "DeepSeek compressed sparse", "CompressedAttention", 2026,
          "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash", sparse=True),
    _spec("v4_hca", "sparse", "DeepSeek heavily compressed", "CompressedAttention", 2026,
          "https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash", sparse=False),
    _spec("csa2", "sparse", "DeepSeek CSA2", "DeepSeekCSA2", 2026,
          "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py"),
    _spec("msa2", "sparse", "MiniMax MSA2", "MiniMaxSparseAttention2", 2026,
          "https://github.com/MiniMax-AI/MSA"),
)
_INDEX = {item.key: item for item in _ENTRIES}
if len(_INDEX) != len(_ENTRIES):
    raise RuntimeError("Attention identifiers must be unique")
ATTENTION_GROUPS = tuple(dict.fromkeys(item.group for item in _ENTRIES))


def list_attention(group: str | None = None) -> tuple[AttentionSpec, ...]:
    """Return all registered variants, optionally restricted to one family."""
    if group is not None and group not in ATTENTION_GROUPS:
        raise ValueError(f"Unknown attention group {group!r}. Choose from {ATTENTION_GROUPS}")
    return tuple(item for item in _ENTRIES if group is None or item.group == group)


def build_attention(key: str, **options) -> nn.Module:
    """Construct an individual operator without allocating a language model."""
    if key not in _INDEX:
        raise ValueError(f"Unknown attention {key!r}. See list_attention()")
    return _INDEX[key].build(**options)
