"""Ouro training objectives, readouts and per-visit cache invariants.

https://arxiv.org/abs/2510.25741
https://huggingface.co/ByteDance/Ouro-1.4B/blob/7ea635b/modeling_ouro.py
"""

from dataclasses import FrozenInstanceError, replace

import pytest
import torch
from torch.nn import functional as F

from coai.cache_utils import DecoderCache
from coai.configuration_utils import PretrainedConfig
from coai.modeling_utils import PreTrainedModel
from coai.models.language.ouro import OuroConfig, OuroForCausalLM, OuroModel


def tiny(**kwargs):
    options = dict(vocab_size=31, hidden_size=24, intermediate_size=37, num_attention_heads=4,
                   num_key_value_heads=2, total_ut_steps=3)
    return OuroConfig(**{**options, **kwargs})


def test_defaults_and_checkpoint_metadata():
    cfg = OuroConfig()
    assert isinstance(cfg, PretrainedConfig) and cfg.model_type == "ouro"
    with pytest.raises(FrozenInstanceError):
        cfg.total_ut_steps = 1
    model = OuroForCausalLM(cfg)
    assert isinstance(model, PreTrainedModel) and isinstance(model.model, PreTrainedModel)
    assert model(torch.tensor([[2, 3]])).shape == (1, 2, cfg.vocab_size)
    metadata = dict(auto_map={"AutoConfig": "configuration_ouro.OuroConfig",
                              "AutoModel": "modeling_ouro.OuroModel",
                              "AutoModelForCausalLM": "modeling_ouro.OuroForCausalLM"},
                    architectures=["OuroForCausalLM"], torch_dtype="bfloat16", use_cache=True)
    assert OuroConfig.from_dict({**cfg.to_dict(), **metadata}) == cfg
    with pytest.raises(ValueError):
        OuroConfig.from_dict({"auto_map": {"AutoModel": "other.Model"}})
    with pytest.raises(ValueError):
        OuroConfig.from_dict({"model_type": "llama"})


@pytest.mark.parametrize("size,depth,count", [("1.4B", 24, 1434652673), ("2.6B", 48, 2667974657)])
def test_published_safetensors_geometry(size, depth, count):
    # https://huggingface.co/ByteDance/Ouro-2.6B/blob/main/model.safetensors
    cfg = OuroConfig.released(size)
    assert cfg.num_hidden_layers == depth and cfg.total_ut_steps == 4
    assert OuroConfig.released(size, thinking=True) == replace(cfg, bos_token_id=1, eos_token_id=2)
    with torch.device("meta"):
        model = OuroForCausalLM(cfg)
    assert len(model.state_dict()) == 11 * depth + 5
    assert sum(p.numel() for p in model.parameters()) == count
    assert model.model.early_exit_gate.weight.shape == (1, 2048)


@pytest.mark.parametrize("options", [
    dict(total_ut_steps=0), dict(total_ut_steps=True), dict(early_exit_step=3),
    dict(early_exit_threshold=-0.1), dict(early_exit_threshold=float("nan")),
    dict(num_key_value_heads=3), dict(head_dim=3),
])
def test_invalid_config(options):
    with pytest.raises(ValueError):
        tiny(**options)


def test_exit_mass_policy_and_weight_sharing():
    model = OuroForCausalLM(tiny(early_exit_threshold=None)).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        model.model.early_exit_gate.weight.zero_()
    visits = []
    hook = model.model.layers[0].register_forward_pre_hook(lambda layer, args: visits.append(args[0]))
    result = model.inspect(ids, output_hidden_states=True, output_attentions=True)
    hook.remove()
    assert len(visits) == 3 and len(model.model.layers) == 2
    assert visits[1] is result.loop_hidden_states[0] and visits[2] is result.loop_hidden_states[1]
    assert len(result.hidden_states) == 7 and len(result.attentions) == 6
    torch.testing.assert_close(result.exit_probs, torch.tensor([.5, .25, .25]).expand(1, 4, 3))
    logits = [model.lm_head(h) for h in result.loop_hidden_states]
    torch.testing.assert_close(result.logits, logits[2])
    for threshold, expected in ((0., 0), (.5, 0), (.51, 1), (.75, 1), (1., 2)):
        readout = model.inspect(ids, exit_threshold=threshold, use_weighted_exit=True)
        assert (readout.exit_steps == expected).all()
        torch.testing.assert_close(readout.logits, logits[expected])
    torch.testing.assert_close(model(ids, exit_at_step=0, exit_threshold=1.), logits[0])
    varying = model.inspect(ids, exit_threshold=torch.tensor([[.1, .5, .75, .9]]))
    torch.testing.assert_close(varying.exit_steps, torch.tensor([[0, 0, 1, 2]]))
    weighted = model.inspect(ids, use_weighted_exit=True, logits_to_keep=2)
    assert weighted.exit_steps is None
    torch.testing.assert_close(weighted.logits, ((2 * logits[0] + logits[1] + logits[2]) / 4)[:, -2:])
    with pytest.raises(ValueError):
        model(ids, exit_at_step=-1)


def test_losses_follow_tokenwise_equations_and_only_adaptive_gate_receives_gradients():
    model = OuroForCausalLM(tiny())
    ids = torch.tensor([[3, 7, 1, 8, 2], [2, 9, 5, 4, 3]])
    labels = ids.clone()
    labels[0, 2:4] = -100
    result = model.inspect(ids, labels=labels, exit_at_step=0)
    logits = torch.stack([model.output(x) for x in result.loop_hidden_states], dim=2)
    weighted = torch.einsum("btj,btjv->btv", result.exit_probs, logits)
    expected = F.cross_entropy(weighted[:, :-1].transpose(1, 2), labels[:, 1:])
    torch.testing.assert_close(result.logits, weighted)
    torch.testing.assert_close(result.loss, expected)
    torch.testing.assert_close(model.loss(ids, labels), expected)

    # Equations 4 and 6, evaluated one supervised target at a time.
    pretrain, adaptive = [], []
    for row, pos in (labels[:, 1:] != -100).nonzero().tolist():
        target = labels[row, pos + 1]
        nll = -logits[row, pos].log_softmax(-1)[:, target]
        p = result.exit_probs[row, pos]
        pretrain.append(p @ nll + .1 * (p @ p.log()))
        gain = (nll[:-1] - nll[1:]).relu().detach()
        ideal = ((gain - .005) * 50).sigmoid()
        predicted = 1 - result.gate_logits[row, pos, 1:].sigmoid()
        adaptive.append(F.binary_cross_entropy(predicted, ideal, reduction="sum") / 3)
    loss = model.loss(ids, labels, loss_mode="pretrain", beta=.1)
    torch.testing.assert_close(loss, torch.stack(pretrain).mean())
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.model.early_exit_gate.weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    loss = model.loss(ids, labels, loss_mode="adaptive")
    torch.testing.assert_close(loss, torch.stack(adaptive).mean())
    loss.backward()
    active = {name for name, p in model.named_parameters() if p.grad is not None}
    assert active == {"model.early_exit_gate.weight", "model.early_exit_gate.bias"}
    assert model.model.early_exit_gate.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["weighted", "pretrain", "adaptive"])
def test_ignored_targets_give_connected_zero(mode):
    model = OuroForCausalLM(tiny())
    ids = torch.tensor([[2, 4, 3]])
    loss = model.loss(ids, torch.full_like(ids, -100), loss_mode=mode)
    assert loss.item() == 0
    loss.backward()
    assert all(p.grad is None or not p.grad.count_nonzero() for p in model.parameters())


def test_bfloat16_exit_rounding_matches_release():
    model = OuroForCausalLM(tiny(total_ut_steps=4, attention_backend="eager")).bfloat16().eval()
    with torch.no_grad():
        model.model.early_exit_gate.weight.zero_()
        model.model.early_exit_gate.bias.fill_(2.)
    result = model.inspect(torch.tensor([[1, 2]]))
    expected = torch.tensor([.87890625, .1064453125, .01287841796875, .00177001953125],
                            dtype=torch.bfloat16)
    torch.testing.assert_close(result.exit_probs[0, 0], expected, atol=0., rtol=0.)
    assert result.exit_steps.eq(2).all()


def test_single_step_and_saturated_gates():
    ids = torch.tensor([[3, 4, 5]])
    single = OuroForCausalLM(tiny(total_ut_steps=1))
    assert single.inspect(ids).exit_probs.eq(1).all()
    torch.testing.assert_close(single.loss(ids), single.loss(ids, loss_mode="pretrain"))
    with pytest.raises(ValueError):
        single.loss(ids, loss_mode="adaptive")
    model = OuroForCausalLM(tiny())
    with torch.no_grad():
        model.model.early_exit_gate.bias.fill_(1000.)
    model.loss(ids, loss_mode="pretrain").backward()
    assert all(p.grad.isfinite().all() for p in model.parameters())


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@torch.no_grad()
def test_cached_suffixes_branches_masks_positions_and_generation(backend):
    model = OuroForCausalLM(tiny(attention_backend=backend, early_exit_threshold=.5)).eval()
    ids = torch.tensor([[0, 1, 2, 3, 4, 7], [5, 6, 0, 8, 9, 2]])
    mask = ids.ne(0)
    positions = model.position_ids_from_mask(mask) + 5
    full = model.inspect(ids, attention_mask=mask, position_ids=positions)
    assert full.exit_steps.unique().numel() > 1
    first, cache = model.decode(ids[:, :3], attention_mask=mask[:, :3], position_ids=positions[:, :3])
    assert isinstance(cache, DecoderCache) and len(cache.layers) == 6
    for key in ("key", "value"):
        assert len({entry[key].data_ptr() for entry in cache.layers}) == 6
        assert all(entry[key].shape == (2, 2, 3, 6) for entry in cache.layers)
        assert not torch.equal(cache.layers[0][key], cache.layers[2][key])
    rest, new = model.decode(ids[:, 3:], cache, attention_mask=mask, position_ids=positions[:, 3:])
    torch.testing.assert_close(torch.cat((first, rest), dim=1), full.logits, atol=3e-6, rtol=2e-5)
    assert new.length == 6 and cache.length == 3
    order = torch.tensor([1, 0, 1])
    branch, _ = model.decode(ids[order, 3:], cache.select(order), attention_mask=mask[order],
                             position_ids=positions[order, 3:])
    torch.testing.assert_close(branch, rest[order], atol=3e-6, rtol=2e-5)
    for row in range(2):
        compact = model(ids[row, mask[row]][None], position_ids=positions[row, mask[row]][None])
        torch.testing.assert_close(full.logits[row, mask[row]], compact[0], atol=3e-6, rtol=2e-5)
    prompt = ids[:, 1:3]
    expected = prompt
    for _ in range(3):
        expected = torch.cat((expected, model(expected)[:, -1].argmax(-1, keepdim=True)), 1)
    for cached in (False, True):
        assert torch.equal(model.generate(prompt, 3, temperature=0., use_cache=cached), expected)
    with pytest.raises(ValueError, match="visit"):
        model.decode(ids[:, 3:], replace(cache, layers=cache.layers[:2]))
    with pytest.raises(ValueError, match="visit"):
        OuroForCausalLM(model.config).decode(ids[:, 3:], cache)
    with pytest.raises(ValueError, match="prefix"):
        model.decode(ids[:, 3:], cache, attention_mask=mask[:, 3:])


@pytest.mark.parametrize("cls", [OuroModel, OuroForCausalLM])
def test_native_roundtrip_and_embedded_inputs(cls, tmp_path):
    model = cls(tiny(tie_word_embeddings=True)).eval()
    ids = torch.tensor([[2, 3, 1]])
    model.save_pretrained(tmp_path)
    loaded = cls.from_pretrained(tmp_path)
    assert loaded.config == model.config and not loaded.training
    torch.testing.assert_close(loaded(inputs_embeds=loaded.embedding(ids)), model(ids), atol=0, rtol=0)
    if cls is OuroForCausalLM:
        assert loaded.output.weight is loaded.embedding.weight


def test_sharded_safetensors_and_checkpointed_training(tmp_path):
    pytest.importorskip("safetensors")
    model = OuroForCausalLM(tiny())
    model.save_safetensors(tmp_path, max_shard_bytes=4096)
    loaded = OuroForCausalLM.from_pretrained(tmp_path).train()
    loaded.gradient_checkpointing_enable()
    ids = torch.tensor([[1, 2, 5, 3]])
    for instance in (model, loaded):
        instance.loss(ids, loss_mode="pretrain").backward()
    for name, param in model.named_parameters():
        torch.testing.assert_close(param.grad, loaded.get_parameter(name).grad, msg=name)
