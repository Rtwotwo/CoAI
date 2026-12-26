"""Native SmolVLM2 video-instruction configurations.

https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct/blob/main/config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/blob/main/config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/config.json
https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/blob/main/generation_config.json
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/configuration_smolvlm.py
"""

from dataclasses import replace

from .configuration_smolvlm import SmolVLMConfig, SmolVLMTextConfig, SmolVLMVisionConfig


def smolvlm2_config(size: str = "256m", *, position_bucket_policy: str = "legacy") -> SmolVLMConfig:
    """Return a fresh native config for 256M, 500M or 2.2B without allocating weights.

    The wrapper JSON contains an out-of-vocabulary padding ID (128002).
    Use the released generation IDs and the text tower's padding ID.
    Chat rendering writes the literal <|im_start|> token separately.
    """
    size = size.lower()
    if size in ("256m", "500m"):
        base = SmolVLMConfig.released(size)
        vision = replace(base.vision_config, position_bucket_policy=position_bucket_policy)
        text = base.text_config
        scale = base.scale_factor
    elif size == "2.2b":
        # Valid patch convolution uses 27 complete patches along each axis.
        vision = SmolVLMVisionConfig(
            image_size=384, patch_size=14, hidden_size=1152, intermediate_size=4304,
            num_hidden_layers=27, num_attention_heads=16, position_bucket_policy=position_bucket_policy,
        )
        # The serialized Llama subconfig omits head counts. Its defaults are
        # 32 query heads and one KV head per query head.
        text = SmolVLMTextConfig(
            vocab_size=49280, hidden_size=2048, intermediate_size=8192,
            num_hidden_layers=24, num_attention_heads=32, num_key_value_heads=32,
            max_position_embeddings=8192, rope_theta=130000.0, rms_norm_eps=1e-5, pad_token_id=2,
        )
        scale = 3
    else:
        raise ValueError("Choose a SmolVLM2 size of 256m, 500m or 2.2b")
    return SmolVLMConfig(
        vision_config=vision, text_config=replace(text, bos_token_id=0, eos_token_id=49279),
        scale_factor=scale, image_token_id=49190, pad_token_id=2, tie_word_embeddings=False,
    )
