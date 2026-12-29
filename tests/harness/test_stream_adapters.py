"""Native decoder, visual snapshot and reversible plugin invariants."""

import pytest
import torch

from coai import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, Llama4Processor
from coai.generation import MultimodalPrefixCache
from coai.harness.skydive import Frame, Message, SkydiveHarness, Snapshot, ToolProposal
from coai.harness.stream.stream_adapters import LocalStreamAdapter, StreamPlugin, StreamRegistry


def text_model(key):
    kwargs = {"vocab_size": 64}
    if key in ("glm4", "deepseek_v3"):
        kwargs.update(hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4)
        if key == "glm4":
            kwargs.update(head_dim=8)
        else:
            kwargs.update(kv_lora_rank=8, q_lora_rank=8, qk_rope_head_dim=4,
                          qk_nope_head_dim=4, v_head_dim=8, first_k_dense_replace=1,
                          moe_intermediate_size=16, n_routed_experts=4, n_group=2,
                          topk_group=1, num_experts_per_tok=2)
    return AutoModelForCausalLM.from_config(AutoConfig.for_model(key, **kwargs)).eval()


def request(text="input", image=None):
    frame = None if image is None else Frame("pixels", image)
    return Snapshot(1, 1, (Message("text", text),), frame)


@pytest.mark.parametrize("key", ["cohere", "cohere2", "coai_gpt_oss", "glm4", "deepseek_v3", "coai_glm_loop", "minimax_m2", "llama4_text"])
def test_text_cached_against_full_recomputation(key):
    torch.manual_seed(411)
    model = text_model(key)
    adapter = LocalStreamAdapter(model, lambda s: [5, 7, 9], max_new_tokens=4,
                                 eos_token_ids=[], render=lambda ids: str(ids[-1]))
    state = adapter.start(request())
    tokens = torch.tensor([[5, 7, 9]])
    for index in range(4):
        with torch.no_grad():
            expected = model(tokens)[:, -1].argmax(-1).item()
        step = adapter.step(state)
        assert (step.token_id, step.text, step.done) == (expected, str(expected), index == 3)
        tokens = torch.cat((tokens, torch.tensor([[expected]])), 1)
    with pytest.raises(ValueError, match="inactive"):
        adapter.step(state)
    adapter.close(state)
    assert state.cache is state.pending is state.logits is None


@pytest.mark.parametrize("key", ["aya_vision", "idefics3", "paligemma", "mllama", "loopvl", "gemma3"])
def test_vision_step_matches_generation(key):
    from coai.models.vlm.aya_vision import AyaVisionProcessor
    from coai.models.vlm.idefics3 import Idefics3Processor
    from coai.models.vlm.paligemma import PaliGemmaProcessor
    from coai.models.vlm.mllama import MllamaProcessor
    from coai.models.vlm.loopvl import LoopVLProcessor
    from coai.models.vlm.gemma3_vl import Gemma3Processor

    torch.manual_seed(23)
    cfg = AutoConfig.for_model(key)
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    ids = [7, 8, 9]
    image = torch.rand(3, 16, 16)
    build = {
        "aya_vision": lambda x: AyaVisionProcessor(cfg)([[x, ids]]),
        "idefics3": lambda x: Idefics3Processor(cfg)([[x, ids]]),
        "paligemma": lambda x: PaliGemmaProcessor(cfg)([ids], [x]),
        "mllama": lambda x: MllamaProcessor(cfg)([[x, ids]]),
        "loopvl": lambda x: LoopVLProcessor(cfg)([ids], images=[[x]]),
        "gemma3": lambda x: Gemma3Processor(cfg)([ids], images=[[x]]),
    }[key]
    inputs = build(image)
    adapter = LocalStreamAdapter(model, lambda s: build(s.frame.payload), max_new_tokens=3,
                                 eos_token_ids=[])
    state = adapter.start(request(image=image))
    actual = [adapter.step(state).token_id for _ in range(3)]
    stop = next(i for i in range(1, 32) if i not in actual and i not in cfg.media_ids)
    expected = model.generate(**inputs, max_new_tokens=3, eos_token_id=stop)
    assert actual == expected[0, -3:].tolist()
    adapter.close(state)


def test_llama4_suppresses_all_six_visual_markers_on_prefill_and_decode():
    torch.manual_seed(57)
    cfg = AutoConfig.for_model("llama4", image_token_index=41, boi_token_index=42, eoi_token_index=43,
                               image_separator_id=44, tile_x_separator_id=45, tile_y_separator_id=46)
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    image = torch.rand(3, 16, 32)
    inputs = Llama4Processor(cfg)([[image, [7, 8, 9]]])
    markers = set(range(41, 47))
    assert set(cfg.media_ids) == markers <= set(inputs["input_ids"][0].tolist())
    adapter = LocalStreamAdapter(model, lambda s: inputs, max_new_tokens=3, eos_token_ids=[])
    assert set(adapter.blocked) == markers
    expected = model.generate(**inputs, max_new_tokens=3, eos_token_id=[])

    def prefer_markers(module, args, logits):
        # Any unsuppressed marker would outrank every text token.
        logits[..., list(markers)] = torch.inf

    with model.lm_head.register_forward_hook(prefer_markers):
        state = adapter.start(request(image=image))
        actual = [adapter.step(state).token_id for _ in range(3)]
        adapter.close(state)
    assert actual == expected[0, -3:].tolist()
    assert markers.isdisjoint(actual)
    with pytest.raises(ValueError, match="Conflicting"):
        LocalStreamAdapter(model, lambda s: inputs, eos_token_ids=[cfg.tile_y_separator_id])


@pytest.mark.parametrize("padding", [(3, 0), (0, 3)], ids=["left", "right"])
def test_llama4_padded_stream_preserves_columns_and_counts_visible_tokens(padding):
    torch.manual_seed(43)
    cfg = AutoConfig.for_model("llama4", text_config=dict(pad_token_id=0, attention_chunk_size=4, floor_scale=3))
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    image = torch.rand(3, 16, 32)
    # An unmasked occurrence of the pad ID is still a visible token.
    inputs = Llama4Processor(cfg)([[image, [7, cfg.pad_token_id, 9]]])
    visible = inputs["input_ids"].size(1)
    inputs["input_ids"] = torch.nn.functional.pad(inputs["input_ids"], padding, value=cfg.pad_token_id)
    inputs["attention_mask"] = torch.nn.functional.pad(inputs["attention_mask"], padding, value=False)
    expected = model.generate(**inputs, max_new_tokens=3, eos_token_id=[])
    store = MultimodalPrefixCache(model, block_size=2, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    direct = LocalStreamAdapter(model, lambda s: inputs, max_new_tokens=3, eos_token_ids=[])
    cached = LocalStreamAdapter(model, lambda s: inputs, max_new_tokens=3, eos_token_ids=[],
                                prefix_cache=store, namespace="padded")
    for adapter, matched in ((direct, 0), (cached, 0), (cached, visible)):
        state = adapter.start(request(image=image))
        assert (state.prompt_tokens, state.matched_tokens) == (visible, matched)
        torch.testing.assert_close(state.cache.key_mask, inputs["attention_mask"])
        assert [adapter.step(state).token_id for _ in range(3)] == expected[0, -3:].tolist()
        adapter.close(state)


def test_cancel_drops_private_suffix_but_keeps_reusable_prefix():
    from coai.models.vlm.idefics3 import Idefics3Processor
    config = AutoConfig.for_model("idefics3")
    model = AutoModelForImageTextToText.from_config(config).eval()
    store = MultimodalPrefixCache(model, block_size=2, max_bytes=1 << 20, max_feature_bytes=1 << 16)
    encode = lambda s: Idefics3Processor(config)([[s.frame.payload, [4, 8, len(s.text) + 9]]])
    stream = LocalStreamAdapter(model, encode, max_new_tokens=4, eos_token_ids=[],
                                prefix_cache=store, namespace="test")
    image = torch.rand(3, 16, 16)
    left = stream.start(request("one", image))
    assert left.matched_tokens == 0
    stream.step(left)
    stream.step(left)
    stream.close(left)
    repeat = stream.start(request("one", image))
    assert repeat.matched_tokens == repeat.prompt_tokens
    assert stream.step(repeat).token_id == left.emitted[0]
    stream.close(repeat)
    edit = stream.start(request("second", image))
    assert 0 < edit.matched_tokens < edit.prompt_tokens
    stream.close(edit)
    changed = stream.start(request("second", 1 - image))
    assert changed.matched_tokens == 0
    stream.close(changed)


def test_mode_weight_owner_and_budget_checks():
    model = text_model("glm4")
    start = lambda: LocalStreamAdapter(model, lambda s: [7])
    adapter = start()
    with pytest.raises(ValueError, match="visual"):
        adapter.start(request(image=torch.ones(2)))
    with pytest.raises(ValueError, match="budget"):
        LocalStreamAdapter(model, lambda s: [], max_new_tokens=0)
    with pytest.raises(ValueError, match="Conflicting"):
        LocalStreamAdapter(model, lambda s: [7], eos_token_ids=[2], forbidden_ids=[2])
    state = adapter.start(request())
    with pytest.raises(ValueError, match="another"):
        start().close(state)
    with torch.no_grad():
        model.embedding.weight[0].add_(1)
    with pytest.raises(RuntimeError, match="changed"):
        adapter.step(state)
    adapter.close(state)
    model.train()
    with pytest.raises(ValueError, match="eval"):
        adapter.start(request())


def test_response_identity_and_no_implicit_tool_execution():
    model = text_model("glm4")
    adapter = LocalStreamAdapter(model, lambda s: [4, len(s.text) + 10], eos_token_ids=[],
                                 propose=lambda ids: ToolProposal("inspect") if len(ids) == 2 else None)
    with SkydiveHarness(adapter) as live:
        live.text("start")
        first = live.tick()[0]
        assert first.kind == "token" and live.is_current(first)
        live.text("change")
        assert not live.is_current(first)
        events = [item for _ in range(4) for item in live.tick()]
        assert all(item.response_id != first.response_id for item in events if item.kind == "token")
        assert any(item.kind == "rejected" for item in events)


def test_registry_drains_leases_before_disposal_and_releases_failed_factories():
    registry = StreamRegistry()
    calls = []
    plugin = StreamPlugin("glm", lambda: LocalStreamAdapter(text_model("glm4"), lambda s: [2]),
                          lambda: calls.append("disposed"))
    registration = registry.install(plugin)
    registration.__enter__()
    with registry.acquire("glm") as adapter:
        registration.__exit__(None, None, None)
        assert calls == []
        with pytest.raises(KeyError):
            with registry.acquire("glm"):
                pass
        with pytest.raises(ValueError, match="draining"):
            with registry.install(plugin):
                pass
        adapter.close(adapter.start(request()))
    assert calls == ["disposed"]
    with registry.install(StreamPlugin("glm", lambda: None, lambda: calls.append("failed"))):
        with pytest.raises(TypeError, match="adapter"):
            with registry.acquire("glm"):
                pass
    assert calls == ["disposed", "failed"]
