"""Idefics3 tensor preprocessing, official release geometry and shared decoding.

https://huggingface.co/HuggingFaceM4/Idefics3-8B-Llama3/blob/main/config.json
"""

import pytest
import torch

from coai import AutoConfig, AutoModel, AutoModelForImageTextToText, Idefics3Config, Idefics3Processor
from coai.harness import MultimodalHarness


def test_released_geometry_and_legacy_tower_names():
    config = Idefics3Config.released()
    schema = config.to_transformers_dict()
    schema["vision_config"]["model_type"] = "idefics3"
    schema["text_config"]["auto_map"] = {
        "AutoConfig": "configuration_idefics3.Idefics3Config",
        "AutoModelForCausalLM": "modeling_idefics3.Idefics3ForVisionText2Text",
    }
    schema.pop("pad_token_id")
    assert AutoConfig.for_model(**schema) == config
    assert "auto_map" in schema["text_config"]
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config)
    assert config.image_seq_len == 169
    assert len(model.state_dict()) == 729
    assert sum(w.numel() for w in model.parameters()) == 8_462_086_384
    schema["text_config"]["auto_map"] = {"AutoModel": "unknown"}
    with pytest.raises(ValueError):
        AutoConfig.for_model(**schema)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("backend", ["eager", "sdpa"])
def test_images_for_training_and_shared_cache(device, backend):
    torch.manual_seed(12)
    cfg = AutoConfig.for_model("idefics3", attention_backend=backend, text_config=dict(num_key_value_heads=2))
    proc = Idefics3Processor(cfg)
    model = AutoModelForImageTextToText.from_config(cfg).to(device)
    rows = [[[1], torch.randn(3, 8, 11), [3], torch.randn(3, 16, 16), [4]], [[1, 0, 4]]]
    train = proc(rows, answers=[[9, 12], [15]], device=device)
    assert train["attention_mask"][1, -4:].all()
    assert train["pixel_attention_mask"].sum().item() == 8 * 11 + 256
    assert train["labels"][train["labels"] != -100].tolist() == [9, 12, 15]
    model.loss(**train, vocab_chunk_size=16).backward()
    assert model.model.connector.modality_projection.proj.weight.grad.abs().sum() > 0
    model.eval()
    prompt = proc(rows, device=device)
    harness = MultimodalHarness(model)
    suffixes = torch.tensor([[11, 9, 3], [7, -100, -100], [8, 6, -100]], device=device)
    lengths, owners = [3, 1, 2], [0, 1, 0]
    prefix = harness.prepare(prompt)
    result = harness.fork(prefix, suffixes, lengths, owners=owners, tile_size=2)
    for i, (length, owner) in enumerate(zip(lengths, owners, strict=True)):
        follow = suffixes.new_tensor([[17, 18]])
        more = suffixes[i, :length].tolist() + follow[0].tolist()
        reference = proc([rows[owner]], answers=[more], device=device)
        reference.pop("labels")
        expected = model(**reference)[0, -3:]
        issued = result.materialize(model, i)
        logits, _ = model.decode(follow, issued)
        torch.testing.assert_close(result.logits[i], expected[0], atol=2e-5, rtol=3e-5)
        torch.testing.assert_close(logits[0], expected[1:], atol=2e-5, rtol=3e-5)
    # A nonzero user-supplied coordinate origin must survive branching.
    ids = prompt["input_ids"]
    prompt["position_ids"] = torch.arange(ids.size(1), device=device)[None] + 37
    prefix = harness.prepare(prompt)
    more = torch.tensor([[9, 10, 11]], device=device)
    issued = harness.fork(prefix, more, owners=[1]).materialize(model, 0)
    assert issued.next_position.item() == 37 + ids.size(1) + more.size(1)
    torch.testing.assert_close(
        issued.kv.layers[1]["key"],
        model.decode(more, prefix.cache.select(torch.tensor([1])))[1].kv.layers[1]["key"],
        atol=2e-5, rtol=3e-5,
    )


def test_processor_rejects_ambiguous_images_and_text():
    config = Idefics3Config()
    processor = Idefics3Processor(config)
    for item in (torch.zeros(3, 16, 16), torch.ones(3, 17, 16), torch.tensor([config.image_token_id]),
                 [config.vocab_size], "unencoded", torch.ones(16, 16)):
        with pytest.raises(ValueError):
            processor([[item]])
    data = processor([[[0, 2]]])
    assert set(data) == {"input_ids", "attention_mask"}
    backbone = AutoModel.from_config(config)
    assert backbone(**data).shape == (1, 2, config.text_config.hidden_size)
