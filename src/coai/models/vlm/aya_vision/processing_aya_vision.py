"""Interleave pretokenized text with normalized, ordered image crops.

Reference for crop and marker ordering
https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/aya_vision/processing_aya_vision.py
"""

import torch
from torch import Tensor


class AyaVisionProcessor:
    """Left-pad ragged requests with one placeholder per projected feature.

    Supply text spans as lists of token IDs and media as floating point CHW
    or NCHW tensors. Each crop must already have the encoder's resolution.
    Supply any chat delimiters, crop separators and thumbnail tokens as text
    spans in their intended order. No implicit resampling or tokenization
    happens here.
    """

    def __init__(self, config):
        self.config = config

    def __call__(self, rows, *, device=None):
        cfg = self.config
        v = cfg.vision_config
        shape = (v.num_channels, v.image_size, v.image_size)
        sequences, crops, counts = [], [], []
        for row in rows:
            sequence, count = [], 0
            for part in row:
                if isinstance(part, Tensor):
                    batch = part.unsqueeze(0) if part.ndim == 3 else part
                    if (batch.ndim != 4 or batch.shape[1:] != shape or not batch.is_floating_point()
                            or not batch.size(0)):
                        raise ValueError(f"Expected one or more normalized crops of shape {shape}")
                    if device is None:
                        device = batch.device
                    crops.append(batch.to(device))
                    count += len(batch)
                    sequence.extend([cfg.image_token_id] * (len(batch) * cfg.image_seq_length))
                elif isinstance(part, (tuple, list)):
                    if any(type(t) is not int or not 0 <= t < cfg.vocab_size or t in cfg.media_ids for t in part):
                        raise ValueError("Use ordinary token IDs and supply images separately")
                    sequence.extend(part)
                else:
                    raise ValueError("Each part must be a text ID list or an image tensor")
            if not 0 < len(sequence) <= cfg.max_position_embeddings:
                raise ValueError("Empty request or expanded sequence exceeds the context limit")
            sequences.append(sequence)
            counts.append(count)
        if not sequences:
            raise ValueError("Expected a nonempty request batch")
        width = max(map(len, sequences))
        padding = cfg.text_config.pad_token_id
        if padding is None and any(len(row) != width for row in sequences):
            raise ValueError("Ragged requests require a pad_token_id")
        tokens = torch.full((len(sequences), width), padding or 0, device=device, dtype=torch.long)
        valid = torch.zeros_like(tokens, dtype=torch.bool)
        for index, sequence in enumerate(sequences):
            tokens[index, -len(sequence):] = torch.tensor(sequence, device=device)
            valid[index, -len(sequence):] = True
        result = {"input_ids": tokens, "attention_mask": valid}
        if crops:
            result["pixel_values"] = torch.cat(crops)
            result["image_counts"] = torch.tensor(counts, device=device)
        return result
