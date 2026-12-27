"""Check continuous generation against unpadded, uncached model forwards.

Sources
-------
src/coai/harness/prefill_inputs.py
src/coai/models/language/llama4/modeling_llama4.py
src/coai/models/vision_language/qwen2_5_vl/position.py
src/coai/models/vision_language/qwen3_vl/position.py
"""

import pytest
import torch

from coai import AutoConfig, AutoModelForImageTextToText
from coai.harness.prefill_inputs import PREFILL_FAMILIES, encode_prompts
from coai.inference import ContinuousBatcher, ContinuousLimits


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _rows(family):
    image = torch.linspace(0.01, 0.93, 3 * 16 * 16).reshape(3, 16, 16)
    other = image.flip(-1)
    if family in ("qwen3_vl", "qwen2_5_vl"):
        # Merged 2x2 and 2x4 grids advance the text cursor by 2 and 4
        # positions despite occupying 4 and 8 physical image slots.
        other = other.repeat(1, 1, 2)
    return {
        "short": [image, [41]],
        "long": [other, [30, 31, 32, 33, 34]],
        "text": [[51, 52, 53]],
    }


def _assert_teacher_forced(model, prompt, events, device):
    """Score every emitted token in one causal forward on this request alone."""
    media = model.config.media_ids
    assert all(event.token_id not in media for event in events)
    tokens = torch.tensor([event.token_id for event in events], device=device)
    inputs = {key: value.to(device) for key, value in prompt.items()}
    length = inputs["input_ids"].size(1)
    # The final prompt column predicts token zero. Each later column sees
    # exactly the preceding emitted tokens, including on a cancelled trace.
    inputs["input_ids"] = torch.cat((inputs["input_ids"], tokens[None, :-1]), dim=1)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"], dtype=torch.bool)
    logits = model(**inputs)[0, length - 1:].float()
    logits[:, list(media)] = -torch.inf
    torch.testing.assert_close(tokens, logits.argmax(-1))
    expected = logits.log_softmax(-1).gather(1, tokens[:, None]).squeeze(1)
    actual = expected.new_tensor([event.logprob for event in events])
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=0)


@torch.no_grad()
def _check_active_decode(config, device, backend):
    torch.random.default_generator.manual_seed(224)
    model = AutoModelForImageTextToText.from_config(config).eval().to(device)
    limits = ContinuousLimits(max_active=4, max_kv_bytes=4 << 20, resident_bytes=1 << 20,
                              max_prefill_tokens=512, max_decode_tokens=512)
    engine = ContinuousBatcher(model, limits, decode_backend=backend, page_size=3)
    rows = _rows(config.model_type)
    prompts = dict(zip(rows, encode_prompts(config, list(rows.values())), strict=True))
    traces = {}

    def submit(name, row):
        assert engine.submit(name, row, namespace="n", max_new_tokens=5, stop_token_ids=()) is None
        traces[name] = []

    def step(*names):
        events = engine.step()
        assert sorted(event.request_id for event in events) == sorted(names)
        for event in events:
            trace = traces[event.request_id]
            assert event.index == len(trace)
            assert event.finish_reason == ("length" if event.index == 4 else None)
            trace.append(event)

    for name, row in rows.items():
        submit(name, row)
    step("short", "long", "text")
    step("short", "long", "text")

    # Drop the widest live history after a decode. Its replay must start
    # at the prompt boundary while the two shorter histories keep growing.
    assert engine.cancel("long") is True
    assert engine.info().active == 2
    submit("replay", rows["long"])
    for _ in range(3):
        step("short", "text", "replay")
    for _ in range(2):
        step("replay")
    assert engine.idle

    assert traces["long"][0].matched_tokens == 0
    assert traces["replay"][0].matched_tokens == prompts["long"]["input_ids"].numel()
    prompts["replay"] = prompts["long"]
    for name, trace in traces.items():
        _assert_teacher_forced(model, prompts[name], trace, device)


PATHS = [(device, "packed") for device in DEVICES] + [("cpu", "paged")]
if torch.cuda.is_available() and not torch.version.hip:
    PATHS.append(("cuda", "paged_cuda"))


@pytest.mark.parametrize("device,backend", PATHS)
@pytest.mark.parametrize("family", PREFILL_FAMILIES)
def test_mixed_length_active_decode_and_prompt_replay(family, device, backend):
    """Compare image and text requests across changes in left padding."""
    _check_active_decode(AutoConfig.for_model(family), device, backend)


@pytest.mark.parametrize("device,backend", PATHS)
def test_llama4_nope_temperature_boundary(device, backend):
    """Cross the first NoPE scale change on the three-token text row."""
    # Keep all rows within one attention chunk to isolate temperature errors.
    config = AutoConfig.for_model("llama4", text_config=dict(
        pad_token_id=0, attention_chunk_size=64, floor_scale=5, attn_scale=16.0,
    ))
    _check_active_decode(config, device, backend)
