# Selective FP32 replay for visual prompts

[Harness](../src/coai/harness/precision_replay.py) · [Example](../examples/precision_replay.py) · [Tests](../tests/harness/test_precision_replay.py)

How often does a small gap between the two highest stored text logits
predict a different greedy token in FP32? How many full forwards does it
cost to recover those decisions? This benchmark measures numerical
agreement. It has no ground truth for visual question answering.

## Experiment choices

| Choice | Default and interpretation |
| --- | --- |
| Models | Native tiny SmolVLM, InternVL with a Llama decoder, Mistral3 and optionally Idefics3. Start with FP32 weights and cast an independent copy to BF16 or FP16. |
| Held-out data | Generate requests independently of model scores. Fix thresholds before evaluation. Each seed changes both inputs and weights. No fitting, mining for flips or downloading checkpoints. |
| Trace | Two frames in order, then a different question about them, then a replacement of just the first frame with that question and answer held fixed. The second projection can survive the edit. |
| Alignment | Each unpadded processor prompt occupies one row. Score all answer positions using fixed preceding answer IDs, or only the first prediction. Never feed a winner back. |
| Controls | FP32 scores the whole sequence without KV or projection reuse. Optional direct low precision uses prefill and decode with private KV. Stored low precision uses the same decode with a byte-bounded visual prefix cache. |
| Gate | Exclude model media IDs and take the raw logit gap in FP32. Greedy ties choose the lowest ID. Select gaps at or below each preset cutoff of 0, 0.002 and 0.01 in separate trials. |
| Cost | Run one new uncached FP32 forward per triggered request and use its predictions only at selected positions. Each policy starts cold. FP32 writes nothing to the store. |
| Metrics | Count position-level flips against FP32 and report request-level replay calls separately. Pool counts across seeds within a family and by request type. Report undefined rates as JSON null. |
| Interface | Use `ReplayRequest` with `replay_precision` for local prompts or `benchmark_precision_replay` for the seeded suite. The CLI writes JSON to stdout and optionally a new file. |

## Run offline

From a checkout with `src` on `PYTHONPATH`, use one CPU thread for the
tiny models. The default run uses BF16, eight triples per seed, four answer
positions and seeds 17, 29 and 43. Each command selects one family.
Use the example script from a checkout or the installed benchmark CLI.

```sh
python examples/precision_replay.py --family smolvlm --groups 1 --seeds 17 29
coai-bench precision-replay --family internvl --first-only --no-direct
coai-bench precision-replay --family mistral3 --device cuda --dtype float16 --output trial.json
python -m pytest -q tests/harness/test_precision_replay.py
```

The module exposes `main(argv=None)` for the `precision-replay` benchmark
dispatcher. It prints the full JSON report and returns zero on success.
`--output` creates a new file and refuses to overwrite an existing result.

## Replay your own prompts

Use a native FP32 model with its corresponding processor. The harness
accepts the ordinary image and question tensors from these processors.
Replace the example image, question and fixed answer IDs with held-out
data from your own split. Choose cutoffs before inspecting that split.

```python
import torch
from coai.harness.precision_replay import ReplayRequest, replay_precision
from coai.models import AutoConfig, AutoModelForImageTextToText, SmolVLMProcessor

torch.manual_seed(17)
config = AutoConfig.for_model("smolvlm")
model = AutoModelForImageTextToText.from_config(config)
processor = SmolVLMProcessor(config)
image = torch.rand(3, 16, 16)
rows = [
    ReplayRequest(processor([[[1], image, [21, 22]]]), [31, 32, 33], "original"),
    ReplayRequest(processor([[[1], 1 - image, [21, 22]]]), [31, 32, 33], "edit"),
]
report = replay_precision(model, rows, dtype="bfloat16", thresholds=(0.0, 0.002, 0.01))
print(report["accuracy"]["policies"])
```

Each request supplies a single unpadded row with pixels, question text
and no labels, projected features or KV. Provide a sequence of text IDs
or an integer tensor shaped `[T]` or `[1, T]`. With `first_only=True`, the
answer can be omitted. The first prediction uses the final prompt logit.
The later ones use exactly `answer[:-1]`, including after a flip. The
reference appends this history to the original processor tensors and runs
one causal forward with `use_cache=False`. The two low-precision paths
prefill the question, then decode that same history as one suffix.

The harness uses one cache namespace per trace. Keep unrelated sessions
in separate calls. It preserves caller training modes, disables autocast
and requests FP32 matrix products and CUDA convolutions during the run.
Run in isolation because precision settings are process-wide. An FP32
cast of previously rounded weights cannot recover the original parameters.
Supply the original FP32 model and allow space for a deep copy during setup.

## Reading the report

`benchmark_precision_replay` returns pooled `accuracy`, `by_case` for
`original`, `new_question` and `changed_frame`, and one entry in `runs`
per seed. Each entry follows the single-model `replay_precision` format.

- **Accuracy.** A flip means the stored winner differs from the FP32
  winner. A tied maximum counts as a tie even if both winners agree.
  `margin_auc` estimates the probability that a flip has a smaller gap than
  an agreement, giving equal gaps half credit. It needs both classes.
  `precision` and `recall` measure detection of flips. `true_corrections`
  counts actual recoveries, `missed_flips` counts ungated disagreements,
  `unnecessary` counts gated agreements and `residual_flips` compares the
  final winners to FP32. Several selected positions can share one replay.
- **Latency.** `latency_ms` reports wall time including cache lookup,
  prefill, decode, score reduction, host decisions and any actual fallback.
  CUDA is synchronized. `replay_total` is part of `total`. The separate
  oracle, setup, transfer of prompts, one discarded warmup per path and
  reporting are excluded from policy time. Inspect individual requests
  for timing variation. These are serial diagnostic timings.
- **Memory.** Model bytes cover parameters and buffers. `max_final_snapshot_bytes`
  measures the largest private KV snapshot with metadata at the end of
  a request. `peak_resident_bytes` is the largest sum of prefix and projected
  tensor bytes sampled after a request. `--max-bytes` and
  `--max-feature-bytes` bound these stores independently. Setting the latter
  to zero disables projection caching. Input tensors, temporary allocations,
  allocator overhead and Python metadata lie outside these figures.
- **Validation.** Each threshold rebuilds the stored trace. Changes in
  the stored winners, margins, reuse statistics or occupancy across policy
  trials stop the run. The reported policy winners come from fresh forwards
  at selected positions. Per-request cache fields show whether the edited
  first frame invalidated contextual KV and the second projection survived.

## Local observations

With one CPU thread on PyTorch 2.14.0+cpu, this command scored 108
requests and 648 positions per family. Repeat it with `internvl`,
`mistral3` and `idefics3` for the other rows.

```sh
python examples/precision_replay.py --family smolvlm --groups 12 --answer-length 6 --seeds 17 29 43 --thresholds 0 0.002 0.01
```

The following counts use BF16 storage. The final five columns use the
0.01 cutoff. Calls count triggered requests. The other counts refer to
individual predictions.

| Family | Flips by seed | Margin AUC | Corrected | Missed | Unnecessary | Calls | Corrected on changed frames |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolVLM | 32, 42, 20 | 0.873 | 51 | 43 | 53 | 74 | 14 of 32 |
| InternVL | 3, 0, 1 | 0.999 | 4 | 0 | 91 | 68 | 2 of 2 |
| Mistral3 | 3, 3, 4 | 0.992 | 10 | 0 | 102 | 74 | 3 of 3 |
| Idefics3 | 29, 39, 33 | 0.844 | 50 | 51 | 65 | 79 | 19 of 37 |

The margin ranked flips above chance in this sample. The useful cutoff
varied. Replaying exact ties alone fixed all four InternVL flips in five
calls. For SmolVLM it fixed only seven of 94 in 14 calls. Mistral3
recovered all ten at 0.002 in 26 calls. There are few positive cases for
two families and the positions within a request are correlated.

Mean wall time in milliseconds per request, including the gate and any
fresh FP32 pass in the policy column, was higher for selective replay
than for running the tiny FP32 model directly. The last column gives peak
sampled cache payload with a 65,536-byte prefix budget and a 4,096-byte
feature budget. Every threshold preserved baseline residency.

| Family | FP32 | Direct BF16 | Stored BF16 | Policy at 0.01 | Peak cache bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolVLM | 8.19 | 21.68 | 21.49 | 27.83 | 69,376 |
| InternVL | 7.92 | 22.52 | 20.42 | 26.35 | 69,376 |
| Mistral3 | 10.75 | 25.77 | 22.74 | 30.50 | 69,632 |
| Idefics3 | 8.21 | 21.72 | 20.89 | 27.68 | 69,632 |

Direct and stored BF16 agreed at every position in these runs. A separate
CPU check of the first seed-17 prompt found that SmolVLM and Idefics3
looked up different patch positions for identical pixels. The first four
IDs were `[0, 0, 1, 2]` in FP32 and `[0, 1, 2, 3]` in BF16. The
[shared vision embedding](../src/coai/models/vision_language/idefics3/vision.py)
computes bucket coordinates in the pixel dtype, where a small boundary
adjustment can round away. The measured disagreement spans the entire
native model. This check does not attribute individual flips to that step.

A small CUDA check on an RTX 3060 Laptop GPU with PyTorch 2.5.1+cu121
used seeds 17 and 29, one triple and six positions per answer. BF16
disagreed with FP32 at four of 36 positions for SmolVLM and zero of 36
for each of InternVL and Mistral3. These checks exercise the CUDA paths.
Random tiny weights and synthetic images cannot establish deployment
latency, a production cutoff or the quality of a trained model.
