# Ouro

[Zhu et al.](https://arxiv.org/abs/2510.25741) describe Ouro as a causal
Transformer that runs the same decoder stack several times. Each layer applies
RMSNorm before and after both attention and SwiGLU. A shared final RMSNorm
produces the input to the next pass, the LM head and the exit gate.

```python
import torch
from coai.models.language.ouro import OuroConfig, OuroForCausalLM

model = OuroForCausalLM(OuroConfig()).eval()
tokens = torch.tensor([[1, 9, 7, 6, 2]])
result = model.inspect(tokens, exit_threshold=0.65, use_cache=True)
print(result.exit_probs[0, -1], result.exit_steps[0, -1])
logits, cache = model.decode(torch.tensor([[3]]), result.past_key_values)
```

The defaults create a small random model. The [example](../examples/ouro.py)
trains both stages, decodes from a cached prefix and reloads a local checkpoint.

## Reading out a prediction

`OuroModel(tokens)` returns the last normalized state. `OuroForCausalLM(tokens)`
returns vocabulary logits. Both models expose `inspect` with one normalized
tensor per pass in `loop_hidden_states`. The gate logits and first-exit
probabilities have shape `[batch, time, total_ut_steps]`. At step *t*, the exit
mass is the surviving probability times the sigmoid of the current gate logit.
The last step receives all remaining mass.

The LM follows [ByteDance's readout order](https://huggingface.co/ByteDance/Ouro-1.4B/blob/7ea635ba1575ae9ab4ae1d83d83e16a6e47fe696/modeling_ouro.py).

1. `exit_at_step` selects a zero-based pass. It defaults to `early_exit_step`.
2. `exit_threshold` selects the first pass whose cumulative probability reaches
   the threshold at each position. It accepts a scalar or a `[batch, time]`
   tensor and defaults to `early_exit_threshold=1.0`. As in the release,
   BF16 rounding can bring the cumulative mass to one before the last pass.
3. To average logits across passes, set `early_exit_threshold=None` in the
   config and pass `use_weighted_exit=True`. Leave the fixed step unset.
4. With all three options disabled, the LM uses the last pass.

`exit_steps` records zero-based choices and is `None` for weighted logits.
All passes run even for early readouts. This keeps the full history available
to later tokens. `decode` consumes just the new IDs. A `DecoderCache` stores
one KV pair per visit in step-major order. When supplying an attention mask,
cover the whole history. Explicit position IDs refer to the new suffix.
`generate` uses the configuration's exit policy.

## Training

Pass unshifted labels to `model.loss(tokens, labels, loss_mode=...)`. Omit
labels to predict the next token in the input. Mark ignored targets with
`-100`. Each objective averages over supervised next-token positions.

| Mode | Objective |
| --- | --- |
| `weighted` (default) | The released implementation applies cross-entropy to the probability-weighted sum of logits. `inspect(tokens, labels=labels)` returns these logits and the same scalar loss, independent of inference choices. |
| `pretrain` | Paper Eq. 4 weights each pass's token cross-entropy by its exit probability, then subtracts `beta` times exit entropy. The default `beta=0.05` follows the four-step recipe. |
| `adaptive` | Paper Eqs. 5–6 train only the gate. For one-based steps 2 through T, the continuation target is `sigmoid(50 * (max(previous_nll - current_nll, 0) - 0.005))`. The loss sums binary cross-entropies on the negated current gate logits and divides by T. |

Adaptive training requires at least two passes. Clear prior gradients with
`optimizer.zero_grad(set_to_none=True)` before switching stages.

## Limit the memory used by the vocabulary head

All three loss modes accept `backend="dense"` (default), `"tiled"` or
[`"cuda"`](linear_ce.md). For weighted prediction the last two move the sum
of the hidden states before the shared linear projection. Floating-point
rounding can change, especially with reduced precision. Pretraining and
adaptive supervision require each step's individual token NLL, so those
paths tile the vocabulary independently for every step. No gradients
through the backbone or the head are retained in the adaptive stage.

```python
import torch
from coai import AutoModelForCausalLM, OuroConfig

model = AutoModelForCausalLM.from_config(OuroConfig())
tokens = torch.randint(model.config.vocab_size, (2, 9))
loss = model.loss(tokens, loss_mode="pretrain", backend="tiled",
                  token_chunk_size=5, vocab_chunk_size=31)
loss.backward()
```

## Checkpoints and numerical coverage

`OuroConfig.released("1.4B")` and `OuroConfig.released("2.6B")` describe
[24](https://huggingface.co/ByteDance/Ouro-1.4B/blob/main/config.json)
and [48](https://huggingface.co/ByteDance/Ouro-2.6B/blob/main/config.json)
physical layers respectively. Both run four passes. Set `thinking=True` for
the [Thinking special token IDs](https://huggingface.co/ByteDance/Ouro-1.4B-Thinking/blob/main/config.json).
Use `OuroForCausalLM.from_pretrained(directory)` with a local config and
matching floating-point SafeTensors or native `model.pt`. Save with
`save_pretrained` or `save_safetensors` in separate directories. Loading reads
data only. Supply token IDs separately.

The [model tests](../tests/models/test_ouro.py) check the objectives, published
parameter counts, cache and reloads. The [offline reference](../tests/reference/test_ouro_parity.py)
maps the sandwich norms onto a Transformers 4.57.3 Gemma2 block with Ouro's
activation and attention scale, then independently unrolls the stack. It
compares states, attention, gates, logits, loss and gradients on tiny tensors.
It does not execute the Hub's custom Python or validate full-checkpoint logits.
