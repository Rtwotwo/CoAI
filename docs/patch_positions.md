# Patch positions under reduced precision

A text winner can change before KV reuse even starts. The first place
to check in SmolVLM and Idefics3 is the learned position lookup in the
vision tower. Adjacent coordinates can round to the same bucket boundary.
This [experiment](../src/coai/harness/vlm/patch_positions.py) intercepts the
integer IDs sent to that table. It compares the same teacher-forced answer
positions with full forwards, direct decoding and stored prefixes.

## Choose a convention

| Policy | Coordinates | Reference |
| --- | --- | --- |
| `legacy` | Scale every fraction toward zero in the pixel dtype | [Transformers 4.57.3](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/smolvlm/modeling_smolvlm.py) |
| `legacy_fp32` | Keep the same formula with FP32 coordinates and boundaries | CoAI paired control |
| `clamped` | Multiply by the reciprocal, clamp the upper end and cast | [Transformers 5.5.4](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/idefics3/modeling_idefics3.py) |
| `clamped_fp32` | Keep the clamped positions in FP32 | [Upstream implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/smolvlm/modeling_smolvlm.py) |

Existing checkpoints default to `legacy`. Choose a policy before building
the model or loading a local checkpoint. Start a fresh store after changing
models. Coordinates use the valid patch rectangle for each packed view.

```python
from coai import AutoConfig, AutoModelForImageTextToText

config = AutoConfig.for_model("smolvlm").with_position_policy("legacy_fp32")
model = AutoModelForImageTextToText.from_config(config).eval()
assert model.config.vision_config.position_bucket_policy == "legacy_fp32"
```

## Reproduce the comparison

```sh
python examples/patch_positions.py
coai-bench patch-positions --device cuda --family smolvlm --seeds 17 29 43 --groups 4
coai-bench patch-positions --device cuda --family idefics3 --seeds 17 29 43 --groups 4
python examples/patch_positions.py --checkpoint /local/SmolVLM-256M-Instruct --device cuda
```

The local checkpoint path requires `tokenizers` and the `weights` extra.
Every trial starts from the same FP32 parameters. Each formula has an
independent FP32 baseline. `changed_patch_ids` counts changed lookup slots
across requests. `full_vs_fp32` counts changed text decisions on identical
histories. `recovered` and `introduced` measure both directions of change.
Neither counter measures answer quality.

## Results on an RTX 3060 Laptop GPU

[Raw decisions](benchmarks/patch-positions-3060.json) with PyTorch 2.5.1+cu121.
Each synthetic row uses 144 answer positions across three random models.
The last row uses one [pinned 256M checkpoint](benchmarks/smolvlm-256m-live.json),
solid red, blue, green and a repeated red input. These four prompts contain
24 answer positions and three distinct pictures.

| BF16 model | Legacy differences | Legacy with FP32 coordinates | Recovered | Introduced | Clamped differences | Clamped with FP32 coordinates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLM fixture | 34 | 2 | 32 | 0 | 1 | 1 |
| Idefics3 fixture | 33 | 1 | 33 | 1 | 6 | 6 |
| SmolVLM-256M-Instruct | 0 | 0 | 0 | 0 | 0 | 0 |

The legacy BF16 rule changed 1,080 of 1,152 lookup slots in each fixture
and 4,092 of 4,096 slots on the released checkpoint. FP32 coordinates
eliminated these ID differences. Simply changing the formula in FP32 changed
33 and 31 synthetic text decisions respectively. Comparing both formulas
to a single baseline would conflate those effects.

Direct and stored BF16 decoding agreed at every measured position. A change
in IDs can leave text predictions intact, as the color prompts demonstrate.
Use [precision replay](precision_replay.md) to study margins on other inputs
and [video windows](video_prefix.md) to audit complete KV states.
