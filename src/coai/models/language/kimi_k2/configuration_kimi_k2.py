"""Kimi K2 text decoder geometry and expert routing policy.

https://huggingface.co/moonshotai/Kimi-K2-Base/blob/main/config.json
https://arxiv.org/abs/2507.20534
"""

from dataclasses import dataclass, field

from ..deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config


def _k2_yarn():
    """The published K2 configuration places both transition bounds at one."""
    return dict(type="yarn", beta_fast=1., beta_slow=1., factor=32.,
                mscale=1., mscale_all_dim=1., original_max_position_embeddings=4096)


@dataclass(frozen=True)
class KimiK2Config(DeepseekV3Config):
    """K2-Base dimensions. Use smaller explicit sizes for random initialization.

    The released FP8 files require external conversion before loading. This
    class reads local floating-point checkpoints and never loads remote code.
    """

    model_type = "kimi_k2"
    vocab_size: int = 163840
    bos_token_id: int | None = 163584
    eos_token_id: int | list[int] | None = 163585
    num_attention_heads: int = 64
    first_k_dense_replace: int = 1
    n_routed_experts: int = 384
    n_group: int = 1
    topk_group: int = 1
    routed_scaling_factor: float = 2.827
    rope_theta: float = 50000.
    max_position_embeddings: int = 131072
    rope_scaling: dict | None = field(default_factory=_k2_yarn)

    def __post_init__(self):
        super().__post_init__()
        if self.n_group != 1 or self.topk_group != 1 or not self.norm_topk_prob:
            raise ValueError("K2 normalizes top-k scores across one expert group")
        if self.attention_bias:
            raise ValueError("K2 projections are bias-free")

    @classmethod
    def from_dict(cls, values):
        for key, expected in (("topk_method", "noaux_tc"), ("scoring_func", "sigmoid"),
                              ("moe_layer_freq", 1), ("num_nextn_predict_layers", 0)):
            if values.get(key, expected) != expected:
                raise ValueError(f"Unsupported Kimi K2 setting for {key}")
        return super().from_dict(values)
