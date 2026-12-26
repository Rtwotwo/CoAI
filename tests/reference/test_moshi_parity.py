"""Offline numerical checks against the Transformers 4.57.3 Moshi implementation.

https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/moshi/modeling_moshi.py
"""

import pytest
import torch
from torch.nn import functional as F

from coai.models.audio_language.moshi import MoshiConfig, MoshiForConditionalGeneration


def test_transformers_temporal_and_depth(monkeypatch):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "4.57.3":
        pytest.skip("Requires Transformers 4.57.3")
    for flag in ("_librosa_available", "_torchvision_available"):
        monkeypatch.setattr(hf.utils.import_utils, flag, False)

    cfg = MoshiConfig(
        vocab_size=41, audio_vocab_size=16, num_codebooks=3, hidden_size=24,
        num_attention_heads=4, num_key_value_heads=2, ffn_dim=56, sliding_window=4,
        depth_hidden_size=16, depth_num_attention_heads=4, depth_num_key_value_heads=2, depth_ffn_dim=40,
    )
    external = hf.MoshiConfig(
        vocab_size=cfg.vocab_size, audio_vocab_size=cfg.audio_vocab_size, num_codebooks=cfg.num_codebooks,
        hidden_size=cfg.hidden_size, num_hidden_layers=cfg.num_hidden_layers, ffn_dim=cfg.ffn_dim,
        num_attention_heads=cfg.num_attention_heads, num_key_value_heads=cfg.num_key_value_heads,
        sliding_window=cfg.sliding_window,
        depth_decoder_config=dict(
            hidden_size=cfg.depth_hidden_size, num_hidden_layers=cfg.depth_num_hidden_layers,
            num_attention_heads=cfg.depth_num_attention_heads, num_key_value_heads=cfg.depth_num_key_value_heads,
            ffn_dim=cfg.depth_ffn_dim, sliding_window=cfg.num_codebooks,
        ),
        # HF constructs a codec even for pre-encoded speech. Keep it tiny and unused.
        audio_encoder_config=dict(
            hidden_size=8, num_filters=4, upsampling_ratios=[2], upsample_groups=8,
            num_attention_heads=2, num_key_value_heads=2, intermediate_size=16, num_hidden_layers=1,
            num_quantizers=3, codebook_size=16, codebook_dim=8, vector_quantization_hidden_dimension=8,
        ),
    )
    external._attn_implementation = "eager"
    external.depth_decoder_config._attn_implementation = "eager"
    ref = hf.MoshiForConditionalGeneration(external).eval()
    model = MoshiForConditionalGeneration(cfg).eval()

    def native_name(name):
        if name.startswith("embed_tokens."):
            return name.replace("embed_tokens.", "model.audio_embeddings.")
        return name.removeprefix("decoder.").replace(".linear.weight", ".weight")

    # Use common, well-scaled weights even for HF's unit-normal flexible projections.
    weights = {}
    for name, param in ref.named_parameters():
        if not name.startswith("audio_encoder."):
            if param.ndim == 3:
                torch.nn.init.normal_(param, std=0.09)
            weights[native_name(name)] = param
    model.load_state_dict(weights, strict=True)

    batch, frames, books = 2, 7, cfg.num_codebooks
    text = torch.randint(cfg.vocab_size, (batch, frames))
    user, moshi = torch.randint(cfg.audio_vocab_size, (2, batch, books, frames))
    actual = model(text, user, moshi, text_labels=text, audio_labels=moshi)

    def previous(ids, initial):
        return F.pad(ids[..., :-1], (1, 0), value=initial)

    def delay(codes):
        return torch.cat((codes[:, :1], previous(codes[:, 1:], cfg.audio_vocab_size)), dim=1)

    # Eager attention in this release builds its causal mask only with an explicit mask.
    expected = ref(
        input_ids=previous(text, cfg.vocab_size),
        user_audio_codes=previous(delay(user), cfg.audio_vocab_size),
        moshi_audio_codes=previous(delay(moshi), cfg.audio_vocab_size),
        attention_mask=torch.ones_like(text), use_cache=False,
    )
    depth_ids = torch.cat((text[:, None], delay(moshi)[:, :-1]), dim=1).transpose(1, 2).reshape(-1, books)
    depth = ref.depth_decoder(
        input_ids=depth_ids, last_hidden_state=expected.last_hidden_state.reshape(-1, 1, cfg.hidden_size),
        attention_mask=torch.ones_like(depth_ids), use_cache=False,
        labels=delay(moshi).transpose(1, 2).reshape(-1, books),
    )
    expected_loss = F.cross_entropy(expected.logits.flatten(0, 1), text.flatten()) + depth.loss

    def check(a, b):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=2e-5)

    check(actual.last_hidden_state, expected.last_hidden_state)
    check(actual.logits, expected.logits)
    check(model.depth_decoder(depth_ids, actual.last_hidden_state.reshape(-1, 1, cfg.hidden_size)), depth.logits)
    delayed = depth.logits.view(batch, frames, books, -1).transpose(1, 2)
    check(actual.audio_logits[:, 0], delayed[:, 0])
    check(actual.audio_logits[:, 1:, :-1], delayed[:, 1:, 1:])
    check(actual.loss, expected_loss)
    actual.loss.backward()
    expected_loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        check(param.grad, weights[name].grad)
