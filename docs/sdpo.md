# Self-Distillation Policy Optimization

[SDPO](https://arxiv.org/html/2601.20802v2) learns from feedback on a fresh
attempt. The student sees a question and generates a response. A verifier
can now supply a tokenized diagnostic, a success flag, or both. The same
policy sees the extra information and scores **the original response**.
Only the student receives gradients.

CoAI's [OPSD trainer](distillation.md) accepts privileged teacher prompts
prepared by the caller. SDPO adds a verifier between sampling and scoring,
constructs per-attempt contexts, and averages over the tokens of attempts
with usable feedback. A successful peer is evidence for the teacher. Its
tokens never replace the actions being optimized.

## Run a small update

With CoAI installed or `src` on `PYTHONPATH`, run
`python examples/sdpo.py`. The [example](../examples/sdpo.py) uses random
GPT-1 and Qwen3.5 text models on a two-token copy task. Its verifier
reports the position, expected ID and observed ID of the first mismatch.
This checks the training path and makes no claim about task accuracy.

```python
import torch
from coai import GPT1Config, GPT1ForCausalLM
from coai.rl.distillation.sdpo import SDPOConfig, SDPOFeedback, SDPOTrainer

torch.manual_seed(47)
student = GPT1ForCausalLM(GPT1Config(23, dim=16, layers=1, hidden_dim=32,
                                    heads=2, max_positions=32))
optimizer = torch.optim.AdamW(student.parameters(), lr=1e-4)

# The two occurrences of each question get independent samples.
prompts = torch.tensor([[1, 3, 4], [1, 5, 6]]).repeat_interleave(2, dim=0)

def verify(questions, sample):
    # A binary verifier suffices when a peer solves the same question.
    solved = (sample.responses == questions[:, 1:]).all(dim=1)
    return SDPOFeedback(success=solved)

cfg = SDPOConfig(max_new_tokens=2, solution_prefix=(7,), reprompt_suffix=(9,))
trainer = SDPOTrainer(student, optimizer, cfg)
metrics = trainer.step(prompts, verify, generator=torch.Generator().manual_seed(44))
```

Here `student` is a CPU CoAI causal LM with at least ten vocabulary entries.
The optimizer must cover all trainable student parameters and no external
parameters. The IDs in the example are synthetic. Encode your actual
template fragments with the model's tokenizer.

## Feedback and alignment

- Pass unpadded int64 prompts `[B, P]` of equal length. Sampling uses
  the temperature-scaled softmax, stops at the first EOS inclusive or
  `max_new_tokens`, and runs before any feedback is available.
- The callback receives copies of the prompts and a `StudentTrajectory`
  with `responses` and boolean `valid` of shape `[B, T]`. Return an int64
  matrix `[B, F]` for dense feedback, or `SDPOFeedback(tokens, valid,
  success, group_ids, loss_mask)`. Each field is optional. Use the prompt
  device for all tensors. The boolean feedback mask `valid[B, F]` selects
  content tokens in order. An empty row means no environment feedback.
  Unselected IDs can be padding sentinels. Supply any reward thresholding
  in the callback as a boolean `success[B]`.
- The first nonempty successful response with the same prompt IDs and
  optional int64 `group_ids[B]` supplies a demonstration. Padding and the
  final EOS are removed. Each row excludes itself by default. Setting
  `allow_self_solution=True` permits self-selection in batch order. Use
  separate groups if different tasks have identical question tokens.
- The teacher sees the question, the optional `solution_prefix` and
  demonstration, the optional `feedback_prefix` and diagnostic, then
  `reprompt_suffix`. All three fragments default to empty tuples.
  Diagnostics are a fallback unless `feedback_only_without_solution=False`.
  This follows the [official selection code](https://github.com/lasgroup/SDPO/blob/main/verl/trainer/ppo/ray_trainer.py)
  and [configuration](https://github.com/lasgroup/SDPO/blob/main/verl/trainer/config/actor/actor.yaml).
  Template markers alone never enable supervision.
- Both passes predict token `t` after the same actions `y[:t]`. Teacher
  contexts of different lengths are padded on the right after appending
  history. The optional boolean `loss_mask[B, T]` can exclude individual
  predictions while retaining their tokens in later contexts. Rows with
  neither solution nor feedback contribute zero tokens. An empty batch of
  targets skips optimizer weight decay, EMA and the update counter.

For a custom loop, call `sample = trainer.collect(prompts)`, then
`report = trainer.objective(prompts, sample, feedback)` before changing
weights. This computes a loss only. Use `step` to manage optimization and
EMA. An externally supplied response must be nonempty and right padded.

## Image and video feedback

The [multimodal example](../examples/multimodal_sdpo.py) makes two updates
with synthetic feedback and a byte-bounded collection cache. The adapter
supports Gemma 3, LoopVL, [Idefics3](idefics3.md), [Qwen2.5-VL](qwen2_5_vl.md)
and Qwen3-VL, including video. The [timed video example](../examples/qwen2_5_vl_cache.py)
reuses a prompt for collection and rebuilds the vision graph for training.
Use the same tokenizer, response IDs and positive temperature on both
sides. Generate before adding any observations from a verifier.

```python
import torch
from coai import Gemma3Config, Gemma3ForConditionalGeneration, Gemma3Processor
from coai.rl import multimodal_sdpo_loss, sample_multimodal_answers

cfg = Gemma3Config()
model = Gemma3ForConditionalGeneration(cfg)
pack = Gemma3Processor(cfg)
images = [[torch.randn(3, 16, 16)], []]
questions = [[2, 4, 7], [2, 11]]
answers = sample_multimodal_answers(model, pack(questions, images=images),
                                    max_new_tokens=5, temperature=.8)
# These synthetic feedback IDs stand in for tokenized verifier messages.
notes = [[16, 3], [17]]
revised = [q + f for q, f in zip(questions, notes, strict=True)]
rollout = pack(questions, images=images, answers=answers)
feedback = pack(revised, images=images, answers=answers)
objective = multimodal_sdpo_loss(model, rollout, feedback, temperature=.8)
objective.loss.backward()
```

The adapter keeps the first EOS and removes EOS padding. It verifies the
unshifted answer suffix on each side and gathers its preceding hidden
states before applying the vocabulary head. The first answer logit comes
from the final prompt position. Visual markers excluded by generation
are removed from both distributions. LoopVL answer types must match the
labels so the recurrent prompt cannot see the future response. Teacher
features are detached. Use `include_rows` to exclude rows without feedback.
If no rows remain, skip the optimizer update to avoid weight decay.
Only the sampling step can reuse cross-request KV. Replaying the student
requires a fresh differentiable pass through the model.

## Loss for precomputed logits

```python
from coai.rl.distillation.sdpo import sdpo_loss

# Small synthetic inputs illustrate the low-level aligned tensor API.
student_logits = torch.randn(2, 3, 23, requires_grad=True)
teacher_logits = torch.randn_like(student_logits)
response_ids = torch.tensor([[3, 4, 5], [7, 1, 0]])
response_mask = torch.tensor([[True, True, True], [True, True, False]])
report = sdpo_loss(student_logits, teacher_logits, tokens=response_ids,
                   valid=response_mask, method="reverse_kl")
report.loss.backward()
```

Both floating tensors must be `[B, T, V]` on one device with identical
token meanings. This low-level API expects aligned predictions for the
same actions. Use the adapter above to align raw multimodal batches.
The loss detaches the teacher again. The optional boolean `valid[B, T]`
can have gaps and defaults to all positions. Include feedback eligibility
in this mask. Ignored positions are removed before normalization.

Write `p` for student probabilities and `q` for stopped teacher probabilities
after dividing logits by `temperature` (default 1). The implementation follows
[Algorithm 1 and equations 1–2](https://arxiv.org/html/2601.20802v2#S2)
and the [reference training loss](https://github.com/lasgroup/SDPO/blob/main/verl/trainer/ppo/core_algos.py).

| Method | Per-token objective |
| --- | --- |
| `reverse_kl` (default) | `KL(p \|\| q)` over the vocabulary |
| `jsd` | Mean of the two KL divergences to `(p + q) / 2` |
| `sampled` | `-stopgrad(log q[a] - log p[a]) * log p[a]` for student action `a` |

The sampled surrogate can be negative and requires int64 `tokens[B, T]`.
With a fixed prefix and teacher its expected score gradient equals the
reverse KL gradient. Feedback that depends on the sampled action can
change this comparison. Distribution methods optionally keep the student's
`top_k` IDs and collapse all other probabilities into one shared tail bin.

The returned `DistillationResult` has a differentiable token-mean `loss`,
detached exact full-vocabulary `reverse_kl`, detached `token_loss[B, T]`,
and a `tokens` count. When IDs are supplied, `credit[B, T]` is the detached
signed advantage `log q[a] - log p[a]`. Excluded entries are zero.
An empty mask returns a differentiable zero for trainable student logits.

## Scope and state

The default uses current weights for both roles. Optional `ema_rate=r`
creates a frozen copy and blends each teacher parameter with fraction
`r` of the updated student after a successful step. This costs an extra
model copy and assumes static evaluation buffers. Save the EMA teacher
state separately when checkpointing. Sampling and rescoring temporarily
disable dropout and restore each module's training flag. A step clears
gradients on entry and exit and clips the gradient norm before updating.

This is single-device, one-update on-policy training. The caller supplies
the environment, chat formatting and context budget. There is no automatic
truncation, reasoning-trace removal, trust-region teacher, off-policy
correction or distributed rollout engine. The multimodal adapter is separate from the text trainer.
Both estimators use dense logits. Token chunks (default 128) bound each
normalization call. Top-k changes the divergence and still materializes
the full logits for diagnostics. See the [project page](https://self-distillation.github.io/SDPO)
for the authors' experiments.
