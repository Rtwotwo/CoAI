# MiniMax-M2

The native PyTorch text decoder uses `model_type="minimax_m2"`. Its tiny defaults
run on CPU without downloading a tokenizer or weights. Random weights produce
token IDs for testing the API.

```python
import torch
from coai.models.language.minimax_m2 import MiniMaxM2Config, MiniMaxM2ForCausalLM

model = MiniMaxM2ForCausalLM(MiniMaxM2Config()).eval()
prompt = torch.tensor([[1, 2, 3]])
print(model.generate(prompt, max_new_tokens=2, temperature=0))
```

[The offline example](../examples/minimax_m2.py) also trains one batch, checks
chunked prefill against a full pass and streams new tokens.

## Inputs and training

Pass integer `input_ids` of shape `[batch, time]` or floating `inputs_embeds` of
shape `[batch, time, hidden_size]`. A text processor can supply `input_ids` and
an optional binary `attention_mask` with one for visible tokens. The backbone
`MiniMaxM2Model` returns hidden states. The LM returns vocabulary logits.

Use `result = model.inspect(ids, labels=labels, output_router_logits=True)` for logits,
loss, auxiliary loss and per-layer router logits. Labels are unshifted int64
token IDs. Set ignored targets to `-100`. The attention mask excludes padding
from the routing objective. Call `result.loss.backward()` to train or use
`model.loss(ids, labels)` for just the scalar objective.

Each layer normalizes the full query and key projections before splitting
heads. The grouped keys and values stay compact in the cache. The router
selects experts using sigmoid scores plus a per-expert correction bias. It
renormalizes the **uncorrected** scores of those experts for the mixture.
The auxiliary loss uses a separate softmax over raw router logits and is
added to the language loss only when router outputs are requested.

## Padded prompts and cache positions

```python
ids = torch.tensor([[0, 2, 3, 7], [4, 5, 6, 8]])
mask = ids.ne(0)
last, prefix = model.prefill(ids[:, :3], attention_mask=mask[:, :3], chunk_size=2)
suffix, extended = model.decode(
    ids[:, 3:], prefix, attention_mask=mask,
    position_ids=model.position_ids_from_mask(mask)[:, 3:],
    cache_position=torch.tensor([3]),
)
```

`prefill` returns the last visible logits per row and a reusable snapshot.
`decode` consumes only new tokens. The mask covers the complete key history.
Optional `cache_position` enumerates consecutive physical slots, including
padding. The rotary `position_ids` cover only the current input and default to
the physical offsets. For padded batches, prefill derives logical positions
from the mask. Use the same rule on subsequent calls or pass the full history
to `prepare_inputs_for_generation` and run `inspect(**prepared)`.

`decode_hidden` and `output` support shared-prefix scoring and cached streaming.
Use unpadded prompts for `generate` and `stream_generate`. In eager mode,
fully masked queries have uniform attention, matching the upstream decoder.
Chunking can change padded rows while preserving visible-token logits.

## Checkpoints and scope

`save_pretrained` and `from_pretrained` round-trip a strict local checkpoint.
`save_safetensors` writes packed expert weights. The loader also accepts the
split expert matrices written by Transformers 5.5.4. The mapping follows
[the upstream conversion rules](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/conversion_mapping.py).

`MiniMaxM2Config.released()` describes the large
[Transformers 5.5.4 configuration](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/minimax_m2/configuration_minimax_m2.py)
without allocating weights. The [reference decoder](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/minimax_m2/modeling_minimax_m2.py)
defaults to full rotation. Set `rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.5}`
for half-width rotation. Default and linear RoPE are supported. The
[original MiniMax-M2 release](https://huggingface.co/MiniMaxAI/MiniMax-M2/blob/main/config.json)
includes FP8, custom code and multi-token prediction settings. This implementation
targets floating-point text decoder weights and the standard causal LM head.

Run [the native tests](../tests/models/test_minimax_m2.py) with PyTorch and pytest.
[Reference comparisons](../tests/reference/test_minimax_m2_parity.py) additionally
use Transformers 5.5.4 and SafeTensors. All reference models are built locally
from tiny configurations.
