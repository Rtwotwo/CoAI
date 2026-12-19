# Vocabulary-tiled on-policy distillation

[🏠 CoAI](../README.md) · [🧮 Linear objective](../src/coai/rl/distillation/linear.py) · [🎓 Trainer](../src/coai/rl/distillation/trainer.py) · [🧪 Training example](../examples/tiled_distillation.py)

## Train a student

```sh
python examples/tiled_distillation.py
python examples/tiled_distillation.py --self-distill --method beta_opsd
```

Both commands train a two-layer Qwen3.5 decoder on random weights. The first
uses a separate teacher with a wider hidden state. The second reuses the
student under no-grad with extra prompt tokens. No model download is needed.

Enable scoring directly from pre-head features by setting a vocabulary tile
size. Existing configurations default to the original dense path.

```python
from coai.rl import OPDConfig, OPDTrainer

def train_responses(student, teacher, batches, optimizer):
    cfg = OPDConfig(
        method="jsd", teacher_weight=0.4, temperature=0.9,
        chunk_size=64, vocab_chunk_size=4096, max_new_tokens=32,
    )
    trainer = OPDTrainer(student, teacher, optimizer, cfg)
    for prompts in batches:
        yield trainer.step(prompts)
```

For a longer run keep one trainer alive across updates, especially when using
a beta schedule. Use `OPSDTrainer(student, optimizer, cfg)` and provide
`teacher_prompts` to `step` when the teacher shares parameters with the student.
Privileged tokens only enter teacher scoring. Student sampling is unchanged
by that context.

### Inputs and boundaries

- The two policies must agree on token IDs, device and vocabulary size.
  Their widths and prompt lengths may differ. Supply unpadded, equal-length
  prompts within each batch. The first action is predicted from the last
  prompt position. The first EOS contributes to the loss.
- Each model must implement `output(encode(tokens))` with a plain linear
  head or a supported final soft cap. Head biases and tied embeddings are
  supported. Keep the dense path for custom forward logic, model-level hooks,
  projection hooks, adapters on the head or quantized output modules.
- Sampling projects the final prefix position and retains a [batch, vocabulary]
  distribution for multinomial sampling. It still runs the prefix backbone
  on every step. Rescoring selects valid response positions before projection.
- `chunk_size` bounds valid rows and `vocab_chunk_size` bounds columns of
  each projected tile. All classes contribute to the partition. Forward
  projects each tile twice and the first-order backward recomputes the
  needed projections. Scores use FP32 arithmetic for FP16, BF16 and FP32
  inputs. A double student retains FP64. Small differences from native
  reduced-precision projections are expected.
- The two backbones, their parameters, selected hidden states and returned
  gradients still need space. Training a full student head requires its
  weight gradient. Reducing tiles cannot remove that allocation.

## Use the objective without a trainer

```python
import torch
from torch import nn
from coai.rl import linear_distillation_loss

x = torch.randn(2, 3, 12, requires_grad=True)
y = torch.randn(2, 3, 18)
student = nn.Linear(12, 37)
teacher = nn.Linear(18, 37)
actions = torch.tensor([[1, 2, 3], [4, 2, -100]])
result = linear_distillation_loss(
    x, student, y, teacher, actions, actions.ne(-100),
    method="reverse_kl", chunk_size=2, vocab_chunk_size=11,
)
result.loss.backward()
assert x.grad[1, 2].count_nonzero() == 0
assert student.weight.grad is not None and teacher.weight.grad is None
```

The inputs are aligned [batch, response length, hidden width] features.
A boolean mask must describe a nonempty contiguous prefix in each response.
The implementation shares the [online partition](../src/coai/losses/linear.py)
with linear cross entropy and the [credit calculation](../src/coai/rl/distillation/objectives.py)
with the logits API. It averages loss within each response, then over the
batch. The detached reverse KL diagnostic averages all valid tokens together.

Let p be the student, q the fixed teacher, w the teacher fraction and
m = (1 − w)p + wq. The table gives the derivative with respect to the
temperature-scaled student logits before sequence averaging. The implementation
also applies the derivative of temperature division and any final soft cap.
No additional temperature-squared multiplier is used.

| Method | Student score derivative |
| --- | --- |
| Forward KL | p − q |
| Reverse KL | p × (log p − log q − KL(p ‖ q)) |
| Weighted JS | (1 − w) × p × (log p − log m − KL(p ‖ m)) |
| Sampled, vOPD, beta-OPSD | Detached credit × (one-hot action − p) |

The centering terms use the **whole vocabulary**. For vOPD, the sampled
log ratio is centered by reverse KL. For beta-OPSD, the detached student
anchors the interpolated scores. A separate partition normalizes the target
before discounting mismatch across the response. Use the dense logits API
for beta-OPSD with an independent reference policy. Sampled surrogate losses
can be negative.

## Reproduce the measurements

```sh
coai-bench distill
coai-bench distill --device cuda --method jsd --tokens 128 --width 64 --teacher-width 96 --vocab 248320 --tile 64x4096 --tile 128x8192 --tile 128x16384 --budget-mib 112 --include-dense --warmup 2 --repeats 5
coai-bench distill --device cuda --method reverse_kl --tokens 512 --width 128 --teacher-width 256 --vocab 32768 --tile 64x4096 --tile 128x8192 --tile 512x8192 --budget-mib 72 --include-dense --warmup 2 --repeats 5
```

The first command runs on CPU. To contribute a GPU result, append
`--output local-report.json` to a CUDA command and include the revision,
driver and exact flags. Set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` to
match the recorded thread counts. Use a quiet device. Reports preserve
skipped, failed, mismatched and over-budget candidates.

Measurements use synthetic FP32 features on an RTX 3060 Laptop GPU, PyTorch
2.5.1+cu121, two warmups and five timed trials. Each trial includes both
head projections, the objective, reverse KL diagnostic and backward for
student features and head weights. Peak bytes measure extra PyTorch CUDA
allocations above resident inputs. Timing uses synchronized wall time.
The results exclude backbone work, sampling, optimizer state and process
overhead. The CPU oracle uses FP64 dense vocabulary rows and native autograd.
The benchmark checks the loss and both gradients at FP32 precision.

The vocabulary of 248,320 comes from the
[Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json)
and [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/config.json)
configurations. Widths are deliberately reduced to fit a laptop GPU.

| Objective | Rows × columns | Peak | Median | Within budget |
| --- | --- | ---: | ---: | --- |
| [JS](benchmarks/distill-jsd-3060.json) | Dense | 2196.00 MiB | 55.97 ms | No |
| [JS](benchmarks/distill-jsd-3060.json) | 64 × 4096 | 67.74 MiB | 686.14 ms | Yes |
| [JS](benchmarks/distill-jsd-3060.json) | 128 × 8192 | 86.74 MiB | 261.26 ms | Yes |
| [JS](benchmarks/distill-jsd-3060.json) | 128 × 16384 | 112.74 MiB | 162.30 ms | No |
| [Reverse KL](benchmarks/distill-reverse-kl-3060.json) | Dense | 384.01 MiB | 23.32 ms | No |
| [Reverse KL](benchmarks/distill-reverse-kl-3060.json) | 64 × 4096 | 24.02 MiB | 307.52 ms | Yes |
| [Reverse KL](benchmarks/distill-reverse-kl-3060.json) | 128 × 8192 | 41.02 MiB | 68.88 ms | Yes |
| [Reverse KL](benchmarks/distill-reverse-kl-3060.json) | 512 × 8192 | 101.02 MiB | 34.92 ms | No |

For JS the response contains 128 rows and the student and teacher widths
are 64 and 96. For reverse KL the response contains 512 rows, the widths
are 128 and 256 and the vocabulary has 32,768 entries. All recorded candidates
passed the numerical checks. Compare rows within the same workload.

The fastest JS tile under 112 MiB used **86.74 MiB**. It cut the extra
allocation by 96.1% and took 4.67 times as long as the dense baseline.
The student head gradient alone occupied 60.63 MiB. The faster 128 × 16,384
tile missed the budget by 0.74 MiB. For reverse KL the selected tile used
**41.02 MiB** under a 72 MiB budget.

A budget filters measured results. A trial may exceed it. The harness skips
a trial when the score pair alone would exceed the requested budget, unless
`--include-dense` requests the dense baseline explicitly. The recorded runs
include dense trials so their memory cost remains visible.

## Evidence and sources

[Unit tests](../tests/rl/test_linear_distillation.py) cover all six losses,
FP64 finite differences for the three distribution objectives, padded
nonfinite features, uneven tiles, soft caps, frozen parameters, tied heads,
temperature, teacher isolation and complete optimizer steps. The optional
[Transformers 5.5.4 comparison](../tests/models/test_qwen35_reference.py)
uses two tiny upstream Qwen3.5 models, a dense student and an MoE teacher.
It compares the weighted JS loss and every student parameter gradient with
an independent calculation on the upstream full logits. No pretrained
quality or distributed-training claim follows from these tests.

The design draws on [GKD](https://arxiv.org/abs/2306.13649),
[OPSD](https://arxiv.org/abs/2601.18734), [vOPD](https://arxiv.org/abs/2605.07865),
[beta-OPSD](https://arxiv.org/abs/2607.28582) and
[vocabulary tiling](https://arxiv.org/abs/2411.09009).
[TRL completion scoring](https://github.com/huggingface/trl/blob/971b6fb31417ed367832554b695618930e255ad0/trl/trainer/distillation_trainer.py)
and [Liger linear JS](https://github.com/linkedin/Liger-Kernel/blob/b8acbbef029e0ee1de00a2b04c4c858d924387cf/src/liger_kernel/chunked_loss/jsd_loss.py)
are implementation references. This independent PyTorch path keeps CoAI's
per-response reduction, teacher mixture weight convention and trainer API.
