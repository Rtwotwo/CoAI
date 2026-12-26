"""Offline conversion between complete waveforms and physical Moshi frames.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mimi/modeling_mimi.py
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mimi/configuration_mimi.py
"""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from .configuration_moshi import MoshiConfig


class MoshiCodec:
    """Use a caller-supplied Transformers MimiModel in evaluation mode."""

    def __init__(self, mimi, config: MoshiConfig):
        audio = mimi.config
        if audio.codebook_size != config.audio_vocab_size:
            raise ValueError("Mimi codebook_size must match Moshi audio_vocab_size")
        if not audio.num_semantic_quantizers <= config.num_codebooks <= audio.num_quantizers:
            raise ValueError("Moshi num_codebooks must cover Mimi's semantic books and fit its quantizer count")
        self.sampling_rate = audio.sampling_rate
        self.frame_size = audio.frame_size
        self.frame_rate = audio.frame_rate
        if not math.isclose(self.frame_rate * self.frame_size, self.sampling_rate):
            raise ValueError("Mimi frame_rate and frame_size disagree with sampling_rate")
        self.config = config
        self.mimi = mimi.eval()

    def frame_count(self, num_samples: int) -> int:
        """Count physical frames, including a partial final frame."""
        if type(num_samples) is not int or num_samples <= 0:
            raise ValueError("num_samples must be a positive integer")
        return (num_samples + self.frame_size - 1) // self.frame_size

    def _check_codes(self, codes: Tensor) -> None:
        if codes.ndim != 3 or not codes.numel() or codes.size(1) != self.config.num_codebooks:
            raise ValueError("Expected nonempty audio codes [batch, num_codebooks, frames]")
        if codes.dtype not in (torch.int32, torch.long) or codes.device != self.mimi.device:
            raise ValueError("Expected integer audio codes on the Mimi device")
        if codes.min() < 0 or codes.max() >= self.config.audio_vocab_size:
            raise ValueError("Audio codes must be in [0, audio_vocab_size)")

    @torch.no_grad()
    def encode(self, waveform: Tensor, *, sampling_rate: int) -> Tensor:
        """Encode [batch, channels, samples] into [batch, codebooks, frames]."""
        if sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected sampling_rate={self.sampling_rate} Hz")
        if waveform.ndim != 3 or not waveform.numel() or waveform.size(1) != self.mimi.config.audio_channels:
            raise ValueError("Expected nonempty waveform [batch, audio_channels, samples]")
        if waveform.dtype != self.mimi.dtype or waveform.device != self.mimi.device:
            raise ValueError("Waveform must match Mimi's floating-point dtype and device")

        samples = waveform.size(-1)
        frames = self.frame_count(samples)
        # Complete the last frame with silence before Mimi's strided convolutions.
        if samples % self.frame_size:
            waveform = F.pad(waveform, (0, frames * self.frame_size - samples))
        codes = self.mimi.encode(
            input_values=waveform, num_quantizers=self.config.num_codebooks,
            use_streaming=False, return_dict=True,
        ).audio_codes
        self._check_codes(codes)
        if codes.size(0) != waveform.size(0) or codes.size(-1) != frames:
            raise ValueError("Mimi returned an unexpected batch or frame count")
        return codes

    @torch.no_grad()
    def encode_pair(
        self, user_waveform: Tensor, moshi_waveform: Tensor, *, sampling_rate: int,
    ) -> tuple[Tensor, Tensor]:
        """Encode synchronized tracks in user, Moshi order without applying delays."""
        if user_waveform.ndim != 3 or user_waveform.shape != moshi_waveform.shape:
            raise ValueError("Speaker waveforms must have the same shape [batch, channels, samples] before padding")
        if user_waveform.dtype != moshi_waveform.dtype or user_waveform.device != moshi_waveform.device:
            raise ValueError("Speaker waveforms must share a dtype and device")
        tracks = torch.cat((user_waveform, moshi_waveform), dim=0)
        return self.encode(tracks, sampling_rate=sampling_rate).chunk(2, dim=0)

    @torch.no_grad()
    def decode(self, audio_codes: Tensor, *, num_samples: int | None = None) -> Tensor:
        """Decode aligned frames, optionally cropping the last frame to the original length."""
        self._check_codes(audio_codes)
        batch, _, frames = audio_codes.shape
        if num_samples is not None and self.frame_count(num_samples) != frames:
            raise ValueError("num_samples must end in the last supplied frame")
        waveform = self.mimi.decode(audio_codes=audio_codes, return_dict=True).audio_values
        if waveform.shape != (batch, self.mimi.config.audio_channels, frames * self.frame_size):
            raise ValueError("Mimi returned an unexpected waveform shape")
        return waveform[..., :num_samples]
