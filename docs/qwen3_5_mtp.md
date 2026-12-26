# Dense Qwen3.5 multi-token prediction

Attach `Qwen3_5MTP(text_config, mtp_num_hidden_layers)` from
`coai.models.vision_language.qwen3_5_vl.mtp` as the conditional generator's
`.mtp` when the depth is positive. At depth zero, omit the head.
The [0.8B configuration](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/config.json)
specifies one draft layer. Its [checkpoint index](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/2fc06364715b967f1860aea9cf38778875588b17/model.safetensors.index.json)
contains 15 `mtp.*` tensors with 20,452,864 parameters. The parent supplies
the input embeddings and applies its vocabulary projection.

## Aligning the first draft

For each position `t`, the backbone predicts token `t+1`. Once that token is
known or sampled, the draft head can predict token `t+2`.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `hidden_states` | `[B, T, H]` | Backbone output at `t` after its final RMSNorm, before the LM head |
| `next_embeddings` | `[B, T, H]` | Input embedding at `t+1`, including any visual replacement made by the caller |
| `phases` | Two `[B, 1, T, R]` tensors | Cosine and sine at `t` using the backbone's partial interleaved M-RoPE, with `R = text_config.rotary_width` |
| `attention_mask` | Optional boolean `[B, T]` | True makes the pair visible as a key within the causal prefix |

The [vLLM proposer](https://docs.vllm.ai/en/v0.25.0/api/vllm/v1/spec_decode/llm_base_proposer/)
shifts token IDs while retaining the hidden positions. The
[Speculators training implementation](https://github.com/vllm-project/speculators/blob/main/src/speculators/models/mtp/core.py#L270-L281)
also specifies the final normalization and the target offset.

For a contiguous teacher-forced sequence of at least three tokens, let
`hidden`, `embeddings`, `cos`, `sin`, `valid` and `labels` cover the original sequence.
With `-100` as the loss ignore index, the caller can align them as follows.

```python
pairs = valid[:, :-2] & valid[:, 1:-1]
draft = model.mtp(
    hidden[:, :-2], embeddings[:, 1:-1],
    (cos[:, :, :-2], sin[:, :, :-2]), attention_mask=pairs,
)
logits = model.lm_head(draft)
targets = labels[:, 2:].masked_fill(~(pairs & valid[:, 2:]), -100)
```

The mask hides keys without zeroing masked query rows. The caller
handles ignored labels, media boundaries and loss reduction. Gradients flow
through both input streams unless the caller detaches them.

## Computation and limits

The [vLLM predictor](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py)
and [SGLang head](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3_5_mtp.py)
apply separate learned RMS gains to the embedding and hidden state, then
concatenate them in that order. A bias-free projection maps `2H` to `H`.
One `Qwen3_5DecoderLayer` uses gated full attention and a dense SwiGLU MLP.
The final MTP RMSNorm returns `[B, T, H]` ready for the shared LM head.
All RMS gains use the Qwen3.5 convention `1 + weight`.

Each call attends only to the supplied sequence. The head holds no KV cache
and performs no shifting, sampling or verification. A one-token call sees
only that pair. For multiple configured layers, the optional keyword
`spec_step_idx=0` selects one layer modulo depth, following vLLM. The caller
must supply the aligned context for that step. Only the single-layer layout
is verified against the 0.8B checkpoint.

Run `python -m pytest -q tests/models/test_qwen3_5_mtp.py` offline. The tests
check all 15 shapes on the meta device and compare outputs and gradients
against a per-head PyTorch calculation with synthetic weights.
