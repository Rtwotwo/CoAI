"""Text tower import contracts for dense and packed-expert multimodal checkpoints."""

from contextlib import contextmanager
import json
import sys

import pytest
import torch

import coai
from coai import checkpoint_utils as archive
from coai.models.__main__ import main


AUTO = coai.AutoModelForCausalLM
EMBED = "model.language_model.embed_tokens.weight"
HEAD = "lm_head.weight"
VISION = "model.visual.patch_embed.proj.weight"
MTP = "mtp.layers.0.input_layernorm.weight"
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _fixture(*, sparse=False, tied=False, dtype=torch.float32):
    torch.manual_seed(321)
    config_cls = coai.Qwen3_5MoeTextConfig if sparse else coai.Qwen3_5TextConfig
    experts = dict(num_experts=3, num_experts_per_tok=2, moe_intermediate_size=8,
                   shared_expert_intermediate_size=16) if sparse else {}
    cfg = config_cls(
        vocab_size=29, hidden_size=16, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, num_hidden_layers=2, full_attention_interval=2, intermediate_size=24,
        linear_key_head_dim=4, linear_value_head_dim=6, linear_num_key_heads=1,
        linear_num_value_heads=2, tie_word_embeddings=tied, **experts,
    )
    model = AUTO.from_config(cfg).to(dtype=dtype).eval()
    text = cfg.to_dict()
    # Both public 9B and 35B releases represent this flag at the root.
    text.pop("tie_word_embeddings")
    container = dict(model_type="qwen3_5_moe" if sparse else "qwen3_5", text_config=text,
                     tie_word_embeddings=tied, vision_config={"hidden_size": 8})
    tensors = {}
    for key, value in model.state_dict().items():
        target = "model.language_model." + key[6:] if key.startswith("model.") else key
        tensors[target] = value.clone()
    tensors[VISION] = torch.arange(17 * 8).reshape(17, 8)
    tensors[MTP] = torch.randn(16)
    return container, tensors, model


def _write(root, config, tensors, *, sharded=True):
    safe = pytest.importorskip("safetensors.torch")
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if not sharded:
        safe.save_file(tensors, str(root / "model.safetensors"))
        return
    names = [k for k in tensors if k not in (VISION, MTP)]
    groups = (names[::2], names[1::2], [VISION, MTP])
    mapping = {}
    for i, group in enumerate(groups):
        filename = f"part-{i}.safetensors"
        safe.save_file({k: tensors[k] for k in group}, str(root / filename))
        mapping.update(dict.fromkeys(group, filename))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": mapping}), encoding="utf-8",
    )


def _trace_slices(monkeypatch):
    """Trap payload access independently of the model's own byte estimates."""
    safe_open, save_file = archive._safetensors()
    reads = []

    class View:
        def __init__(self, name, view):
            self.name, self.view = name, view

        def get_shape(self):
            return self.view.get_shape()

        def get_dtype(self):
            return self.view.get_dtype()

        def __getitem__(self, region):
            assert self.name not in (VISION, MTP)
            part = self.view[region]
            reads.append((self.name, part.numel() * part.element_size()))
            return part

    class Reader:
        def __init__(self, handle):
            self.handle = handle

        def keys(self):
            return self.handle.keys()

        def get_slice(self, key):
            return View(key, self.handle.get_slice(key))

        def get_tensor(self, key):
            pytest.fail(f"Unexpected full payload read for {key}")

    @contextmanager
    def traced(*args, **kwargs):
        with safe_open(*args, **kwargs) as handle:
            yield Reader(handle)

    monkeypatch.setattr(archive, "_safetensors", lambda: (traced, save_file))
    return reads


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("sparse,tied", [(False, True), (False, False), (True, False)])
@pytest.mark.parametrize("sharded", [True, False])
def test_exact_transfer_budget_and_generation(tmp_path, monkeypatch, device, sparse, tied, sharded):
    config, tensors, model = _fixture(sparse=sparse, tied=tied)
    if tied:
        del tensors[HEAD]
    _write(tmp_path, config, tensors, sharded=sharded)
    reads = _trace_slices(monkeypatch)
    report = AUTO.inspect_text_checkpoint(tmp_path)
    assert report.compatible and report.verification == "headers"
    assert report.mtp_tensors == report.vision_tensors == 1
    assert report.text_shards == (2 if sharded else 1)
    assert report.shards == (3 if sharded else 1)
    assert report.parameter_count == sum(p.numel() for p in model.parameters())
    assert report.parameter_bytes == 4 * report.parameter_count
    assert not reads
    with pytest.raises(ValueError, match="max_parameter_bytes"):
        AUTO.from_multimodal_pretrained(tmp_path, max_parameter_bytes=report.parameter_bytes - 1)
    assert not reads
    # The 61-byte budget forces a split within a single embedding row.
    result = AUTO.from_multimodal_pretrained(
        tmp_path, device=device, max_slice_bytes=61, max_parameter_bytes=report.parameter_bytes,
    )
    assert sum(n for _, n in reads) == report.parameter_bytes
    assert max(n for _, n in reads) <= 61
    assert result.config == model.config
    assert not result.training
    assert (result.embedding.weight is result.lm_head.weight) == tied
    expected = model.to(device)
    torch.testing.assert_close(result.state_dict(), expected.state_dict(), atol=0, rtol=0)
    ids = torch.tensor([[3, 5, 1, 2, 1, 7]], device=device)
    _, cache = result.prefill(ids[:, :4], chunk_size=3)
    logits, _ = result.decode(ids[:, 4:], cache)
    torch.testing.assert_close(logits, expected(ids)[:, 4:], atol=1e-5, rtol=1e-4)
    result.loss(ids).backward()
    assert result.embedding.weight.grad.isfinite().all()
    # Limit instrumentation to the selective import. The ordinary local
    # checkpoint reader may materialize whole tensors on reloading.
    monkeypatch.undo()
    output = tmp_path / "text"
    result.cpu().save_safetensors(output)
    restored = AUTO.from_pretrained(output)
    torch.testing.assert_close(result(ids.cpu()), restored(ids.cpu()), atol=0, rtol=0)


@pytest.mark.parametrize("multimodal", [False, True])
def test_cpu_safetensors_assignment_alignment(tmp_path, multimodal):
    """Catch offset storage even on CPUs whose kernels give identical logits."""
    pytest.importorskip("safetensors")
    if multimodal:
        model = coai.AutoModelForImageTextToText.from_config(coai.Qwen3_5Config())
    else:
        _, _, model = _fixture(sparse=True)
    # Small recurrent vectors shift the following weights within the packed file.
    model.save_safetensors(tmp_path)
    restored = type(model).from_pretrained(tmp_path, device=torch.device("cpu"))
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
    for name, parameter in restored.named_parameters():
        assert parameter.data_ptr() % 64 == 0, name


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("representation", ["head_only", "both"])
def test_tied_embeddings_and_stored_precision(tmp_path, dtype, representation):
    config, tensors, original = _fixture(tied=True, dtype=dtype)
    if representation == "head_only":
        del tensors[EMBED]
    _write(tmp_path, config, tensors)
    report = AUTO.inspect_text_checkpoint(tmp_path)
    assert report.compatible and report.parameter_bytes == report.parameter_count * 2
    result = AUTO.from_multimodal_pretrained(tmp_path, max_slice_bytes=128)
    assert result.lm_head.weight is result.embedding.weight
    assert result.lm_head.weight.dtype == dtype
    torch.testing.assert_close(result.state_dict(), original.state_dict(), atol=0, rtol=0)


def test_tied_value_conflict_cannot_pass_load(tmp_path):
    config, tensors, _ = _fixture(tied=True)
    tensors[HEAD][-1, -1] += 10
    _write(tmp_path, config, tensors)
    assert AUTO.inspect_text_checkpoint(tmp_path).compatible
    with pytest.raises(ValueError, match="Tied"):
        AUTO.from_multimodal_pretrained(tmp_path, max_slice_bytes=128)


@pytest.mark.parametrize("failure", ["missing", "unknown", "shape", "integer", "wrong_index", "extra_index"])
def test_reject_invalid_archive_before_first_payload(tmp_path, monkeypatch, failure):
    config, tensors, _ = _fixture()
    if failure == "missing":
        del tensors[HEAD]
    elif failure == "unknown":
        tensors["model.visual_extra.mystery"] = torch.zeros(2)
    elif failure == "shape":
        tensors[HEAD] = tensors[HEAD].T.contiguous()
    elif failure == "integer":
        tensors[EMBED] = tensors[EMBED].int()
    _write(tmp_path, config, tensors)
    if "index" in failure:
        # Even a skipped tensor must be assigned to the correct shard.
        path = tmp_path / "model.safetensors.index.json"
        index = json.loads(path.read_text(encoding="utf-8"))
        if failure == "wrong_index":
            index["weight_map"][VISION] = "part-0.safetensors"
        else:
            index["weight_map"]["mtp.absent"] = "part-2.safetensors"
        path.write_text(json.dumps(index), encoding="utf-8")
    reads = _trace_slices(monkeypatch)
    if "index" not in failure:
        assert not AUTO.inspect_text_checkpoint(tmp_path).compatible
    with pytest.raises(ValueError):
        AUTO.from_multimodal_pretrained(tmp_path)
    assert not reads


def test_index_only_preflight_never_requires_a_shard(tmp_path, monkeypatch, capsys):
    config, tensors, _ = _fixture(sparse=True)
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    path = tmp_path / "model.safetensors.index.json"
    mapping = dict.fromkeys(tensors, "absent.safetensors")
    path.write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")
    monkeypatch.setattr(archive, "_safetensors", lambda: pytest.fail("Unexpected SafeTensors import"))
    monkeypatch.setattr(sys, "argv", ["coai-models", "inspect-text", str(tmp_path), "--index-only"])
    assert main() == 0
    report = json.loads(capsys.readouterr().out)
    assert report["verification"] == "index" and report["compatible"]
    assert report["selected_tensors"] == len(tensors) - 2
    assert report["parameter_bytes"] is None
    with pytest.raises(ValueError, match="Missing or nonlocal"):
        AUTO.from_multimodal_pretrained(tmp_path)
    mapping.pop(HEAD)
    path.write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")
    assert main() == 1
    assert json.loads(capsys.readouterr().out)["missing"] == [HEAD]


@pytest.mark.parametrize("bad", [
    '{"weight_map":{"a":"part.safetensors","a":"other.safetensors"}}',
    '{"weight_map":{"a":"../escape.safetensors"}}',
    '{"weight_map":{"a":"C:\\\\folder\\\\data.safetensors"}}',
    '{"weight_map":{"a":"unexpected.pt"}}',
])
def test_reject_ambiguous_or_nonlocal_index_entries(tmp_path, bad):
    path = tmp_path / "model.safetensors.index.json"
    path.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        archive.read_shard_index(path)


@pytest.mark.parametrize("field", ["quantization_config", "auto_map", "model_type", "text_config",
                                   "output_gate_type", "tie_word_embeddings"])
def test_reject_unsupported_or_conflicting_configuration(tmp_path, field):
    config, _, _ = _fixture()
    if field == "output_gate_type":
        config["text_config"][field] = "sigmoid"
    elif field == "tie_word_embeddings":
        config["text_config"][field] = True
    else:
        config[field] = "unsupported"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        AUTO.inspect_text_checkpoint(tmp_path, index_only=True)


@pytest.mark.parametrize("value", ["false", 0, None])
def test_nested_embedding_flag_requires_boolean(value):
    """Do not turn a serialized string into an accidental parameter alias."""
    config, _, _ = _fixture()
    del config["tie_word_embeddings"]
    config["text_config"]["tie_word_embeddings"] = value
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        coai.Qwen3_5TextConfig.from_text_config(config)
