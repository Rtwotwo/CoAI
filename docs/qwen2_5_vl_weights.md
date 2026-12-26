# Qwen2.5-VL-7B-Instruct weights

The [native model](qwen2_5_vl.md) and [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py)
agree on all 729 state-dict names and shapes for conditional generation.
The input embedding and output projection are separate parameters. Together
the two towers and the head contain 8,292,166,656 parameters.

## Checkpoint names

The [official config](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json)
stores text settings at the top level. Its [five-shard index](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/model.safetensors.index.json)
uses the classic names below. The native `from_state_dict` loader preserves
each suffix and changes the prefix according to the target class.

| Classic checkpoint | Conditional generation | Backbone | Tensors |
| --- | --- | --- | ---: |
| `visual.*` | `model.visual.*` | `visual.*` | 390 |
| `model.embed_tokens.*`, `model.layers.*`, `model.norm.*` | `model.language_model.*` | `language_model.*` | 338 |
| `lm_head.weight` | `lm_head.weight` | Omit before loading | 1 |

Pass the full state to `Qwen2_5_VLForConditionalGeneration`. For
`Qwen2_5_VLModel`, remove only `lm_head.weight` from the classic state.
The generic [header inspection](../src/coai/checkpoint_utils.py) and
the loader apply the same key mapping. Both reject duplicate aliases.
An incompatible shape is reported under the canonical name. Use
`inspect_checkpoint(directory, Qwen2_5_VLForConditionalGeneration)`
to audit a local archive without materializing its tensors.

## Reproduce offline

With the repository's `reference` dependencies installed, run from the checkout root.

```sh
python -m pytest -q tests/reference/test_qwen2_5_vl_schema.py
```

The [schema test](../tests/reference/test_qwen2_5_vl_schema.py) gives each
parser a fresh copy of the published configuration and constructs both models
on `torch.device("meta")`. The patch kernel is `[1280, 3, 2, 14, 14]` and the
merger projects 5120 features to 3584. Each of the 28 text layers has four
KV heads of width 128, giving key and value matrices of `[512, 3584]`.

The test checks the SHA-256 digest of the sorted index names joined by LF
and the index's total of 16,584,333,312 BF16 bytes. The strict loader needs
materialized inputs, so each synthetic tensor expands one distinct CPU scalar
to the reference shape. Checking storage identity catches swapped tensors
even when their shapes match.

The index supplies names, shard assignments and total bytes. Individual
shapes come from the two model classes. No weight shards are downloaded or
evaluated. The [tiny-model tests](../tests/reference/test_qwen2_5_vl_parity.py)
cover numerical parity and local SafeTensors exchange.
