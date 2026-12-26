"""Layer parity with the optional LoopVL runtime on synthetic patch-aligned images.

https://github.com/Tier-Flow/LoopVL/tree/6c14bed1d62fbecb559d5902459c6093c38da405/runtime
Run in an isolated environment with Transformers 5.15.1 and the reviewed
runtime on PYTHONPATH. No checkpoint, remote import or tokenizer is required.
"""

from dataclasses import asdict

import pytest
import torch

from coai import LoopVLConfig, LoopVLForConditionalGeneration, LoopVLProcessor


def _references(cfg):
    hf = pytest.importorskip("transformers")
    if hf.__version__ != "5.15.1":
        pytest.skip("Requires the isolated Transformers 5.15.1 environment")
    pytest.importorskip("hrm_penguin")
    from hrm_penguin.recurrent.hrm_multimodal import MultimodalHrmTextModel
    from hrm_penguin.vision.encoder import install_penguin_sdpa, install_penguin_transformers_compatibility
    from hrm_penguin.vision.encoder import compute_default_rope_parameters
    from penguin_encoder.modeling_penguinvl_encoder import VisualRotaryEmbedding
    from hrm_penguin.vision.projector import VisionProjector
    from penguin_encoder.configuration_penguinvl_encoder import PenguinVLVisionEncoderConfig
    from penguin_encoder.modeling_penguinvl_encoder import PenguinVLVisionEncoderModel
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    # The reference compatibility shim modifies a global Transformers registry.
    # Restore it once the vision model has cached its RoPE initialization.
    shim = not hasattr(VisualRotaryEmbedding, "compute_default_rope_parameters")
    previous = dict(ROPE_INIT_FUNCTIONS)
    try:
        install_penguin_transformers_compatibility()
        if shim:
            VisualRotaryEmbedding.compute_default_rope_parameters = staticmethod(compute_default_rope_parameters)
        params = asdict(cfg.vision_config)
        vision = PenguinVLVisionEncoderConfig(**params)
        tower = PenguinVLVisionEncoderModel._from_config(vision, dtype=torch.float32, attn_implementation="sdpa")
        install_penguin_sdpa(tower)
    finally:
        if shim:
            del VisualRotaryEmbedding.compute_default_rope_parameters
        ROPE_INIT_FUNCTIONS.clear()
        ROPE_INIT_FUNCTIONS.update(previous)
    text = cfg.text_config
    config = hf.HrmTextConfig(
        vocab_size=text.vocab_size, hidden_size=text.hidden_size, intermediate_size=text.intermediate_size,
        num_layers_per_stack=text.num_layers_per_stack, num_hidden_layers=text.num_hidden_layers,
        H_cycles=text.H_cycles, L_cycles=text.L_cycles, L_bp_cycles=list(text.L_bp_cycles),
        head_dim=text.head_dim, num_attention_heads=text.num_attention_heads, prefix_lm=True,
        num_key_value_heads=text.num_attention_heads, embedding_scale=text.embedding_scale,
        max_position_embeddings=text.max_position_embeddings, pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    core = MultimodalHrmTextModel(config, gate_dim=cfg.gate_dim)
    projection = VisionProjector(cfg.vision_config.hidden_size, text.hidden_size)
    return tower.eval(), projection.eval(), core.eval()


@torch.no_grad()
@pytest.mark.parametrize("merge", [1, 2])
def test_visual_encoder_projection_and_recurrent_stacks(merge):
    torch.manual_seed(123)
    cfg = LoopVLConfig()
    model = LoopVLForConditionalGeneration(cfg).eval()
    processor = LoopVLProcessor(cfg)
    image = torch.randn(3, 8, 16)
    batch = processor([[3, 4]], images=[[image]], headers=[[1]], answers=[[5, 6]], merge_size=merge)
    batch.pop("labels")
    model.language_model.model.visual_gate.out_proj.weight.normal_(std=0.2)
    tower, projection, core = _references(cfg)
    tower.load_state_dict(model.vision_encoder.model.state_dict(), strict=True)
    projection.load_state_dict(model.projector.state_dict(), strict=True)
    core.load_state_dict(model.language_model.model.state_dict(), strict=True)
    patches = batch["pixel_values"]
    actual = model.vision_encoder(patches, batch["grids"])
    reference = tower(patches, torch.tensor([[1, 2, 4]]), torch.tensor([merge]))
    torch.testing.assert_close(actual, reference, atol=4e-6, rtol=4e-5)
    projected = projection(reference)
    torch.testing.assert_close(model.projector(actual), projected, atol=4e-6, rtol=4e-5)

    ids = batch["input_ids"]
    visual = ids == cfg.image_token_id
    instruction = torch.zeros_like(visual)
    instruction[:, -4:-2] = True
    embeddings = core.embed_tokens(ids.masked_fill(visual, 0))
    embeddings[visual] = projected
    # Construct the coordinates independently, including the diagonal
    # positions of the two instruction tokens and two answer tokens.
    h, w = 2 // merge, 4 // merge
    index = torch.arange(h * w)
    tail = torch.arange(4) + 1 + max(h, w)
    axes = torch.stack([torch.cat([torch.zeros(1, dtype=torch.long), axis + 1, tail])
                        for axis in (index // w, index % w)])[:, None]
    calls = []

    def capture(module, args, result):
        calls.append(result.detach().clone())

    hooks = [stack.register_forward_hook(capture) for stack in (core.L_module, core.H_module)]
    try:
        target = core(inputs_embeds=embeddings, attention_mask=batch["attention_mask"],
                      token_type_ids=1 - batch["token_type_ids"], rope_position_ids=axes,
                      visual_mask=visual, instruction_mask=instruction, use_cache=True)
    finally:
        for hook in hooks:
            hook.remove()
    state = model.inspect(**batch, use_cache=True, output_invocations=True)
    torch.testing.assert_close(state.position_ids, axes)
    assert len(state.invocation_states) == len(calls) == 8
    for expected, output in zip(calls, state.invocation_states, strict=True):
        torch.testing.assert_close(output, expected, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(state.last_hidden_state, target.last_hidden_state, atol=2e-5, rtol=1e-4)
    for ref, slot in zip(target.past_key_values.layers, state.past_key_values.kv.layers, strict=True):
        torch.testing.assert_close(slot["key"], ref.keys, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(slot["value"], ref.values, atol=2e-5, rtol=1e-4)

    # Physical KV columns count every patch. The next logical coordinate
    # advances by the longer side of the grid, followed by four text IDs.
    suffix = torch.tensor([[10, 11]])
    logical = torch.arange(2)[None] + 1 + max(h, w) + 4
    expected = core(input_ids=suffix, rope_position_ids=logical,
                    past_key_values=target.past_key_values, use_cache=True)
    actual = model.inspect(suffix, past_key_values=state.past_key_values, use_cache=True)
    torch.testing.assert_close(actual.position_ids[0], logical)
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state, atol=2e-5, rtol=1e-4)
    for ref, slot in zip(expected.past_key_values.layers, actual.past_key_values.kv.layers, strict=True):
        torch.testing.assert_close(slot["key"], ref.keys, atol=2e-5, rtol=1e-4)
        torch.testing.assert_close(slot["value"], ref.values, atol=2e-5, rtol=1e-4)
