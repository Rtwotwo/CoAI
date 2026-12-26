# Qwen3.5 multimodal generation

Train the vision merger, replay a partially paused batch, or audit a local
checkpoint. The public family key is `qwen3_5`. The existing keys
`qwen3_5_text` and `qwen3_5_moe_text` remain separate and load their original
text-only checkpoints.

## Start on CPU

Run `python examples/qwen3_5_vl.py` from an installed checkout for one
training step and cold versus warm generation. Run
`python examples/hybrid_multimodal.py` for per-layer numerical checks.
Both use randomly initialized small models. The resulting IDs have no
semantic interpretation.

```python
import torch
from coai import AutoConfig, AutoModelForImageTextToText, Qwen3_5Processor
from coai.models.vision_language.qwen3_5_vl import Video
from coai.optim import build_optimizer

torch.manual_seed(7)
cfg = AutoConfig.for_model("qwen3_5", mtp_num_hidden_layers=1)
model = AutoModelForImageTextToText.from_config(cfg)
process = Qwen3_5Processor(cfg)
frames = Video(torch.rand(3, 3, 16, 16), timestamps=[[7], [9]])
rows = [[[3], torch.rand(3, 16, 24), [4]], [[6], frames, [11]], [[7, 8]]]
inputs = process(rows, answers=[[9, 7, 11], [12, 8], [9, 3]])
opt = build_optimizer(model, lr=1e-4, backend="foreach", foreach_max_bytes=1048576,
                      module_lrs={"model.visual": 1e-5, "model.visual.merger": 2e-4})
terms = model.training_loss(**inputs, mtp_weight=.1, token_chunk_size=8, vocab_chunk_size=32)
terms.loss.backward()
opt.step()
opt.zero_grad(set_to_none=True)
model.eval()
prompt = process(rows, return_mm_token_type_ids=True)
logits, cache = model.prefill(**prompt)
scores, next_cache = model.decode(torch.tensor([[7], [12], [4]]), cache)
assert next_cache.length == cache.length + 1
print(terms.language_targets, terms.draft_targets, scores.shape)
```

The [processor](../src/coai/models/vision_language/qwen3_5_vl/processing_qwen3_5_vl.py)
expects pretokenized text, normalized CHW images and TCHW video. Align height
and width to patch size times merge size. Provide one optional timestamp
token sequence per temporal patch. It performs no tokenization, resizing,
color conversion or chat formatting. Supply answer IDs separately to mask
the prompt. Use `model.generate(**prompt, max_new_tokens=8)` for text output.
For arbitrary user media, apply the released preprocessing and tokenizer
settings first.

## Inspect the implementation

- [Configuration](../src/coai/models/vision_language/qwen3_5_vl/configuration_qwen3_5_vl.py)
  parses the nested released schema. `Qwen3_5Config.released()` describes
  the 0.8B shape. Constructing that config alone does not load any weights.
- [Vision](../src/coai/models/vision_language/qwen3_vl/vision.py) embeds
  spatiotemporal patches. Qwen3.5 inserts the merged tokens once. Its
  configuration rejects Qwen3-VL DeepStack residuals.
- [Backbone](../src/coai/models/vision_language/qwen3_5_vl/modeling_qwen3_5_vl.py)
  tracks physical key columns separately from the three rotary coordinates.
  The released model rotates 64 of 256 channels in full attention. M-RoPE
  allocates 11, 11 and 10 frequency pairs to time, height and width.
- [Gated DeltaNet](../src/coai/nn/attention/linear/qwen.py) updates a
  convolution halo and an FP32 memory matrix. [Grouped execution](recurrent_batch.md)
  ignores gaps, including a whole paused suffix.
- [MTP](qwen3_5_mtp.md) consumes a final language state at t, rotary phases
  at t and an embedding at t+1 to predict t+2. The optional auxiliary loss
  uses draft layer zero and skips non-text teacher inputs. It is a local
  training objective. Generation uses the primary decoder.
- [Replay](hybrid_multimodal.md) reconstructs the full prefix at each
  boundary. [Cross-request reuse](hybrid_prefix.md) snapshots every recurrent
  boundary, retains only new K/V columns and rejects stale weights. For very
  small blocks, recurrent snapshots can cost more than recomputation saves.

## Check a released checkpoint

Use a local, unquantized [Qwen3.5-0.8B snapshot](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)
with its configuration, SafeTensors index and all referenced files. Install
the weights extra. The checker accepts a local directory and never executes
Hub code. Use the [5.5.4 environment](qwen3_5_parity.md) for the optional
reference. The second command measures native stored precision on CUDA.

```sh
python tools/check_qwen3_5_vl.py /path/to/Qwen3.5-0.8B --reference
python tools/check_qwen3_5_vl.py /path/to/Qwen3.5-0.8B --device cuda
```

The [checker](../tools/check_qwen3_5_vl.py) loads all 488 archived tensors,
including 15 draft tensors, and restores the tied vocabulary projection.
The resulting model has 873,438,784 parameters. File SHA-256 was
`04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`.
The primary decoder comparison uses the
[Transformers 5.5.4 implementation](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py).
Both sides ran in FP32 on CPU. The inputs are deterministic IDs and
synthetic patches. The final column compares CoAI's cached suffix against
its own full recomputation for the last prompt position and three text tokens.

| Fixture | Matching argmax positions | Max absolute logit error vs upstream | Max cached logit error |
| --- | ---: | ---: | ---: |
| Text | 5 / 5 | 3.53e-5 | 8.58e-6 |
| Image | 12 / 12 | 9.82e-5 | 7.63e-6 |
| Video and image | 31 / 31 | 3.37e-4 | 1.26e-5 |

[Full numerical report](benchmarks/qwen3_5-0.8b-fp32.json). These checks cover the short sequences above. They do not measure answer
quality, long-context scaling, full-model training or equivalence of draft
generation. The [small reference tests](../tests/reference/test_qwen3_5_vl_parity.py)
also cover pixel and parameter gradients. Re-run them after changing the
processor, rotary indexing or recurrent scan.
