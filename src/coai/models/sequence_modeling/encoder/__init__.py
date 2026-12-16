"""Encoder

Continuous feature sequences drive bidirectional encoding and teacher-forced sequence
decoding.

Reference: https://arxiv.org/abs/1706.03762
"""

from .configuration_encoder import EncoderConfig
from .modeling_encoder import Encoder, EncoderBlock, Seq2SeqTransformer

__all__ = ["Encoder", "EncoderBlock", "EncoderConfig", "Seq2SeqTransformer"]
