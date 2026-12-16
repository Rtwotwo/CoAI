"""Small independently serialized OpenAI and Transformers checkpoint fixtures."""

from dataclasses import asdict
import json

import pytest
import torch
from torch.nn import functional as F

import coai
from coai.models.language.gpt1 import pack_story_choices


def test_original_story_head_and_cross_shard_numpy_import(tmp_path):
    np = pytest.importorskip("numpy")
    cfg = coai.GPT1Config(17, dim=12, heads=3, layers=2, hidden_dim=24, max_positions=16)
    lm = coai.GPT1ForCausalLM(cfg).eval()
    stack = lm.transformer
    arrays = [stack.positions_embed.weight, stack.tokens_embed.weight]
    for block in stack.h:
        for layer in (block.attn.c_attn, block.attn.c_proj, block.ln_1, block.mlp.c_fc, block.mlp.c_proj, block.ln_2):
            arrays.extend((layer.weight[None] if layer.weight.ndim == 2 else layer.weight, layer.bias))
    flat = torch.cat([x.detach().flatten() for x in arrays]).numpy()
    (tmp_path / "params_shapes.json").write_text(json.dumps([list(x.shape) for x in arrays]))
    for i, part in enumerate(np.array_split(flat, 10)):
        np.save(tmp_path / f"params_{i}.npy", part)
    model = coai.GPT1ForCausalLM.from_openai(tmp_path, heads=3)
    ids = torch.tensor([[1, 2, 3]])
    torch.testing.assert_close(model(ids), lm(ids))
    assert model.lm_head.weight is model.embedding.weight
    joint = coai.GPT1DoubleHeadsModel.from_openai(tmp_path, heads=3, special_tokens=3, max_positions=11)
    torch.testing.assert_close(joint.transformer.tokens_embed.weight[:17], stack.tokens_embed.weight)
    torch.testing.assert_close(joint.transformer.positions_embed.weight, stack.positions_embed.weight[:11])
    stories, valid, positions = pack_story_choices(
        [[1, 3], [2]], [[[2, 4, 6], [3]], [[5], [6, 7]]],
        start_id=17, delimiter_id=18, classify_id=19, pad_id=0, max_length=11,
    )
    labels = torch.tensor([1, 0])
    scores = joint(stories, valid=valid, labels=labels, choice_positions=positions)
    assert scores.lm_logits.shape == (2, 2, 10, 31)
    expected = []
    table = torch.cat([joint.transformer.tokens_embed.weight, joint.transformer.positions_embed.weight])
    for i in range(2):
        for j in range(2):
            tokens = stories[i, j, valid[i, j]]
            x = joint.transformer(tokens[None])[0]
            torch.testing.assert_close(scores.pooled[i, j], x[-1])
            expected.append(F.cross_entropy(x[:-1] @ table.T, tokens[1:]))
    torch.testing.assert_close(scores.lm_loss, torch.stack(expected).mean())
    torch.testing.assert_close(scores.loss, F.cross_entropy(scores.choice_logits, labels) + .5 * scores.lm_loss)
    scores.loss.backward()
    assert joint.classifier.weight.grad.abs().sum() and joint.transformer.tokens_embed.weight.grad.abs().sum()
    joint.save_pretrained(tmp_path / "joint")
    restored = coai.AutoModelForMultipleChoice.from_pretrained(tmp_path / "joint").eval()
    padded = stories.masked_fill(~valid, -1)
    torch.testing.assert_close(restored(padded, valid=valid).choice_logits, scores.choice_logits)
    (tmp_path / "params_2.npy").unlink()
    with pytest.raises(ValueError, match="numbered"):
        coai.GPT1Model.from_openai(tmp_path, heads=3)


def test_choice_dropout_is_shared_across_alternatives():
    cfg = coai.GPT1Config(17, dim=12, heads=3, layers=1, hidden_dim=24, max_positions=9,
                          dropout=.5, attention_dropout=0.)
    head = coai.AutoModelForMultipleChoice.from_config(cfg).train()
    # Isolate shared table and readout dropout from independent residual dropout.
    head.transformer.h.eval()
    tokens = torch.randint(0, 17, (2, 1, 9)).expand(2, 3, 9)
    out = head(tokens, include_positions=False)
    assert out.lm_logits.size(-1) == 17
    torch.testing.assert_close(out.choice_logits, out.choice_logits[:, :1].expand(-1, 3))
    with pytest.raises(ValueError):
        head(tokens, valid=tokens == -1)


def _original(model):
    """Build the fused layout independently from the importer's name map."""
    values = {"embedding.weight": model.model.embed_tokens.weight, "norm.scale": model.model.norm.weight,
              "unembedding.weight": model.lm_head.weight}
    for i, layer in enumerate(model.model.layers):
        attn, mlp = layer.self_attn, layer.mlp
        root = f"block.{i}."
        values[root + "attn.sinks"] = attn.sinks
        values[root + "attn.norm.scale"] = layer.input_layernorm.weight
        values[root + "mlp.norm.scale"] = layer.post_attention_layernorm.weight
        for field in ("weight", "bias"):
            values[root + "attn.qkv." + field] = torch.cat(
                [getattr(module, field) for module in (attn.q_proj, attn.k_proj, attn.v_proj)])
            values[root + "attn.out." + field] = getattr(attn.o_proj, field)
            values[root + "mlp.gate." + field] = getattr(mlp.router, field)
        for n, proj in enumerate(("gate_up_proj", "down_proj"), 1):
            values[root + f"mlp.mlp{n}_weight"] = getattr(mlp.experts, proj).transpose(1, 2).contiguous()
            values[root + f"mlp.mlp{n}_bias"] = getattr(mlp.experts, proj + "_bias")
    return values


@pytest.mark.parametrize("original", [True, False])
@pytest.mark.parametrize("packed", [True, False])
def test_oss_import_handles_fused_qkv_and_cross_shard_scales(tmp_path, original, packed):
    save = pytest.importorskip("safetensors.torch").save_file
    config = coai.GptOssConfig(23, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                               num_local_experts=3, num_attention_heads=4, num_key_value_heads=2,
                               head_dim=8, sliding_window=3, rope_factor=32.)
    source = coai.GptOssForCausalLM(config).eval()
    raw = asdict(config)
    if original:
        raw["num_experts"] = raw.pop("num_local_experts")
        raw["experts_per_token"] = raw.pop("num_experts_per_tok")
        raw["rope_scaling_factor"] = raw.pop("rope_factor")
    else:
        raw["model_type"] = "gpt_oss"
        raw["rope_scaling"] = {"rope_type": "yarn", "factor": raw.pop("rope_factor"), "truncate": False}
    (tmp_path / "config.json").write_text(json.dumps(raw))
    with torch.no_grad():
        for key, p in source.named_parameters():
            if key.endswith(("gate_up_proj", "down_proj")):
                # Nibbles 1 and A expand to 0.5 and -1.0 at exponent zero.
                p[:, ::2] = .5
                p[:, 1::2] = -1.
            elif key.endswith(("bias", "sinks")):
                p.normal_(0, .02)
    weights = _original(source) if original else source.state_dict()
    first, second = {}, {}
    for key, value in weights.items():
        if packed and key.endswith(("mlp1_weight", "mlp2_weight", "gate_up_proj", "down_proj")):
            e, rows, cols = value.shape if original else value.transpose(1, 2).shape
            sep = "." if original else "_"
            first[key + sep + "blocks"] = torch.full((e, rows, cols // 32, 16), 0xA1, dtype=torch.uint8)
            second[key + sep + "scales"] = torch.full((e, rows, cols // 32), 127, dtype=torch.uint8)
        else:
            (first if "norm" not in key else second)[key] = value.detach()
    save(first, tmp_path / "first.safetensors")
    save(second, tmp_path / "second.safetensors")
    mapping = {k: ("first.safetensors" if k in first else "second.safetensors") for k in [*first, *second]}
    index = tmp_path / "model.safetensors.index.json"
    if not original:
        index.write_text(json.dumps({"weight_map": mapping}))
    model = coai.GptOssForCausalLM.from_checkpoint(tmp_path, dtype=torch.float32, experts_per_read=2)
    assert not model.training and model.config == config
    for k, v in source.state_dict().items():
        torch.testing.assert_close(model.state_dict()[k], v)
    ids = torch.randint(0, 23, (2, 8))
    torch.testing.assert_close(model(ids), source(ids))
    if packed:
        for backend in (["torch", "cuda"] if torch.cuda.is_available() else ["torch"]):
            device = "cpu" if backend == "torch" else "cuda"
            frozen = coai.GptOssForCausalLM.from_checkpoint(
                tmp_path, dtype=torch.float32, device=device, packed_backend=backend, experts_per_read=2,
            )
            assert not any(p.requires_grad for p in frozen.parameters())
            assert frozen.model.layers[0].mlp.experts.gate_up_proj_blocks.dtype == torch.uint8
            routes = []
            actual = frozen(ids.to(device), routes=routes)
            assert len(routes) == 2
            torch.testing.assert_close(actual.cpu(), model(ids), atol=3e-5, rtol=3e-5)
            _, cache = frozen.prefill(ids[:, :5].to(device), chunk_size=2)
            suffix, _ = frozen.decode(ids[:, 5:].to(device), cache)
            torch.testing.assert_close(suffix, actual[:, 5:], atol=3e-5, rtol=3e-5)
            if backend == "torch":
                frozen.save_pretrained(tmp_path / "local")
                restored = coai.GptOssForCausalLM.from_pretrained(tmp_path / "local").eval()
                with torch.no_grad():
                    torch.testing.assert_close(restored(ids), actual)
    else:
        with pytest.raises(ValueError, match="must be packed"):
            coai.GptOssForCausalLM.from_checkpoint(tmp_path, packed_backend="torch")
    mapping[next(iter(first))] = "second.safetensors"
    index.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError, match="index"):
        coai.GptOssForCausalLM.from_checkpoint(tmp_path)
