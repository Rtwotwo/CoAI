# CRISP for concise generation

[Implementation](../src/coai/rl/distillation/privileged.py) · [CPU example](../examples/privileged_distillation.py) · [Tests](../tests/rl/test_privileged.py)

CRISP teaches a causal language model to answer more briefly when the user
gives an ordinary prompt. The student samples one response to the ordinary
prompt. A snapshot of the same model sees an additional instruction to be
concise and scores the student's response, one prefix at a time. At inference
you use the student alone.

This is Sang et al.'s [Compressed Reasoning via Iterative Self-Policy Distillation](https://arxiv.org/html/2603.05433v8),
originally called [OPSDC](https://arxiv.org/html/2603.05433v2).
CoAI's [OPSD trainer](distillation.md) scores with the current model.
[SDPO](sdpo.md) can build contexts from feedback and select the student's
top tokens. CRISP holds a snapshot fixed for a window of updates and uses
**the teacher's** top tokens to define a common vocabulary partition.

## Run a local experiment

From a checkout with PyTorch and CoAI installed, run
`python examples/privileged_distillation.py`. Alternatively, set
`$env:PYTHONPATH=(Resolve-Path src).Path` in PowerShell first.

The example first trains a tiny GPT-1 to copy a color in two styles. This
supervised warm-up stands in for loading an instruction-following checkpoint.
CRISP itself uses only paired prompts. Before and after training, the script
samples 256 unprivileged responses with the same evaluation seed. It reports
mean length including EOS and counts an answer as correct if it ends in the
requested color followed by EOS. The two questions repeat, so this measures
behavior on the training prompts. Evaluate both task quality and length on
held-out data before deploying a compressed model.

## Train an existing CoAI decoder

Supply a trainable causal LM and a batch of original and concise prompts.
For example, render the same chat twice and add “Keep only the essential
reasoning steps” to the teacher's system message. Include the same assistant
generation marker in both. Keep answers and teacher instructions out of
the student's inputs.

```python
import torch
from coai import GPT1Config, GPT1ForCausalLM
from coai.rl import CRISPConfig, CRISPTrainer

model = GPT1ForCausalLM(GPT1Config(
    16, dim=24, layers=1, hidden_dim=48, heads=2, max_positions=16, dropout=0.,
))
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-6)
trainer = CRISPTrainer(model, optimizer, CRISPConfig(
    eos_token_id=2, max_new_tokens=6, teacher_top_k=8, refresh_interval=50,
))
rng = torch.Generator().manual_seed(19)
metrics = trainer.step(torch.tensor([[1, 5, 6]]), teacher_prompts=torch.tensor([[1, 9, 5, 6]]),
                       generator=rng)
torch.save(trainer.state_dict(generator=rng), "crisp.pt")
trainer.load_state_dict(torch.load("crisp.pt", weights_only=True), generator=rng)
```

Both prompt tensors are unpadded int64 matrices on the model device.
Bucket by the two prompt lengths. A batch may pair a short student matrix
with a longer teacher matrix. The trainer checks batch size, vocabulary and
distinct conditioning per row. The caller must pair the same question and
tokenizer and verify that the instruction elicits useful concise behavior.
Allow for the longer prompt plus the response history in the context window.

`collect(prompts, generator=...)` samples from the full temperature-scaled
softmax. `objective(prompts, trajectory, teacher_prompts=...)` scores a
fresh trajectory without changing weights. For ordinary training, `step`
does both, clips the gradient, updates the student once and clears gradients.
The initial snapshot scores updates 1 through M. Immediately after update M,
the trainer copies the student state into the teacher for the next window.
`refresh_interval=None` freezes the initial snapshot. Save immediately after
an update. The trainer stores both models, optimizer, update count and optional
sampling generator. Restore with the same configuration, optimizer type and
generator device. Save data-loader position and other RNG streams separately.
Recreating the teacher from the current student would change mid-window targets.

## Loss and masks

`crisp_loss(student, teacher, tokens, valid, ...)` takes aligned floating
logits of shape `[B,T,V]`, int64 actions and a boolean `[B,T]` mask.
Each row starts with the first response prediction from the final prompt
position. Include the first EOS, exclude later positions and right-pad
nonempty responses. Masked IDs may be sentinels. Only valid rows enter
softmax. Prompts and padding receive no loss. The sampled prefix and teacher
are detached. Only the student distribution receives derivatives.

Let $p$ and $q$ denote the student and teacher probabilities at a valid
position. For the teacher's top $k$ IDs $H$, define $R$ as all remaining
IDs and $p_R$ and $q_R$ as their total masses. The default Miles objective
averages the following quantity over valid tokens in the batch.

$$
D = \sum_{v\in H} p_v \log(p_v/q_v) + p_R\log(p_R/q_R).
$$

Both models retain full softmax denominators. CoAI evaluates both remaining
masses directly by log-sum-exp over excluded IDs. This avoids subtracting
near-unit probabilities and the floor used for sparse server scores in
the [reference loss](https://github.com/HJSang/CRISP_Reasoning_Compression/blob/c4a4c261c92117471f2462668649f3f40305d29d/miles/miles/backends/training_utils/loss/hub/crisp_topk.py).
The partition KL lower-bounds full reverse KL and can miss disagreements
inside the tail. An integer $k\ge V$ omits the tail and keeps token averaging.
`teacher_top_k=None` selects the original verl recipe, full KL averaged
within each response and then across responses.

For integer k, the optional Miles `late_anchor=(start, end)` linearly
reduces the weight from one at start to zero at end using zero-based response
indices. Equal endpoints mask positions from start onward. The token count
in the denominator stays fixed. `token_loss` includes these weights and is
zero on padding. `reverse_kl` always reports the unweighted full-vocabulary
token mean. Only `loss` retains the graph. There is no sampled credit term.

## Scope and verification

This implementation uses a local full model copy and dense logits for
single-turn text. It promotes half-precision scores to FP32 and chunks
valid rows during scoring. Chunking does not eliminate dense model outputs
or autograd storage. The [public rollout implementation](https://github.com/HJSang/CRISP_Reasoning_Compression/blob/c4a4c261c92117471f2462668649f3f40305d29d/miles/miles/rollout/crisp.py)
also supports remote teacher scoring. Distributed serving, adapter swapping,
multimodal input processing and multi-turn routing are outside this trainer.

The tests calculate the partition loss and logit gradients independently,
check the two reductions on uneven responses, compare GPT-1 parameter
gradients with individual causal prefixes, and verify snapshot boundaries.
Run `python -m pytest -q -p no:cacheprovider tests/rl/test_privileged.py`.
