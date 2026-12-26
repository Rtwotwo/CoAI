# Entropy-aware on-policy distillation

This module implements the external-teacher EOPD objective of Jin et al.,
[ICML 2026](https://proceedings.mlr.press/v306/jin26e.html).
The equations below follow [Sections 2.3 and 4, Algorithm 1 and Appendix I](https://arxiv.org/html/2603.07079v2).
The [authors' repository](https://github.com/WLS04/EOPD) provides their training setup.

## Train a causal student

```python
import torch
from coai import GPT1Config, GPT1ForCausalLM
from coai.rl.distillation.advanced_opd import EOPDConfig, EOPDTrainer

def model(width):
    return GPT1ForCausalLM(GPT1Config(
        31, dim=width, layers=1, hidden_dim=64, heads=2, max_positions=32,
    ))

student, teacher = model(16), model(32)
optimizer = torch.optim.AdamW(student.parameters(), lr=0.001)
config = EOPDConfig(max_new_tokens=5, eos_token_id=2, minibatch_size=2)
trainer = EOPDTrainer(student, teacher, optimizer, config)
prompts = torch.tensor([[1, 5], [1, 6], [1, 7], [1, 8]])
metrics = trainer.step(prompts, generator=torch.Generator().manual_seed(42))
```

Use distinct models on one device with the same token IDs and vocabulary.
The optimizer must contain every trainable student parameter and no foreign
parameters. Prompts are unpadded, equal-length int64 rows. Both contexts must
accommodate the prompt and up to `max_new_tokens - 1` response tokens.

Each `step` samples one fresh full-softmax continuation per prompt. The first
EOS counts. Later padding is excluded. `collect` returns an `EOPDTrajectory`
with responses, a boolean validity mask and detached behavior log probabilities
rescored before any updates. A shuffled pass uses each prompt once. For each
minibatch, `objective(prompts, trajectory)` scores the same causal prefixes
with both models in evaluation mode and gradients enabled only for the student.
The fixed teacher is queried per minibatch instead of caching teacher outputs
for the whole rollout. The original module training flags are restored.

Set `minibatch_size` below the rollout batch size to allow the probability
ratio to move away from one after the first optimizer step. The default
`None` gives one update per batch. The paper uses 128 prompts and minibatches
of 32. The example uses smaller sizes.

## Loss on aligned logits

```python
from coai.rl.distillation.advanced_opd import eopd_loss

# Use a small sampled batch to inspect the standalone loss.
student_logits = torch.randn(2, 4, 32, requires_grad=True)
teacher_logits = torch.randn_like(student_logits)
with torch.no_grad():
    behavior = torch.distributions.Categorical(logits=student_logits)
    responses = behavior.sample()
    behavior_log_probs = behavior.log_prob(responses)
valid = torch.ones_like(responses, dtype=torch.bool)
result = eopd_loss(student_logits, teacher_logits, responses, valid,
                   old_log_probs=behavior_log_probs, top_k=16,
                   entropy_threshold=0.8, alpha=1.0, clip_epsilon=0.2)
result.loss.backward()
```

Supply floating logits of shape `[B,T,V]` after causal alignment. Row zero
predicts the first response token from the final prompt token. Responses
(int64), mask (bool) and sampled behavior log probabilities (floating) all
have shape `[B,T]`. Each response must have a nonempty valid prefix and only
right padding. Omit `old_log_probs` only for an unchanged behavior policy.
The loss then uses detached current log probabilities for the old scores.
Temperature defaults to 1 and must match sampling and both scoring passes.

For action $a$ let $p,q,b$ be current student, teacher and behavior
probabilities. Equations (7) and (8) use a fixed advantage
$A=\log q(a)-\log b(a)$ and ratio $r=p(a)/b(a)$. The sampled term is

$$
L_\mathrm{OPD}=\max(-rA,-\mathrm{clip}(r,1-\epsilon,1+\epsilon)A).
$$

The implementation applies the sign-dependent bound in log space before
exponentiation. The default $\epsilon=0.2$ is a configurable implementation
choice. The paper's defaults are $\tau=0.8$ nats, $\alpha=1$ and $k=16$.
For the teacher's top $\min(k,V)$ IDs $S$, let $u_i=q_i/\sum_{j\in S}q_j$.
Equations (9) and (10) give

$$
L=L_\mathrm{OPD}+\alpha\,\mathbf{1}[H(q)>\tau]
\sum_{i\in S}u_i\big(\log u_i-\log p_i\big).
$$

Entropy uses all teacher probabilities. The student retains its full softmax
denominator. Each minibatch averages over all valid actions as in Algorithm 1,
line 13. Longer responses contribute proportionally more tokens. Only
`EOPDResult.loss` carries gradients. It can be negative. The detached
`reverse_kl` is the exact mean full-vocabulary KL from student to teacher.
The other diagnostics include token losses, signed advantages in `credit`,
teacher entropy, the strict gate, gated forward KL before weighting and the
active clipping mask. Padding has zero diagnostics and zero student gradient.

Step metrics average losses and fractions by valid token count. `grad_norm`
averages the pre-clipping norm over minibatches. `updates` counts cumulative
optimizer steps. A later minibatch failure leaves completed updates in place.

## Scope and verification

Scoring uses dense logits, with log-softmax in FP32 or FP64 for double
students. `chunk_size` bounds active rows per loss call to log-softmax.
Model logits and backward activations still scale with vocabulary size.
This path covers external-teacher OPD, full-softmax sampling and a single
pass over each rollout. Vocabulary tiling, top-p rollout filtering, privileged
self-distillation and distributed teacher serving are outside its scope.

With this checkout's `src` on the Python path, run
`python examples/advanced_opd.py` for an offline demonstration and
`python -m pytest tests/rl/test_advanced_opd.py` for value, gradient, padding,
teacher isolation and optimization checks. The example evaluates both terms
on two fixed prompts. At a fresh policy, averaging the sampled term over all
possible first actions yields exact reverse KL. Adding the gated forward term
gives the expected first-token objective. The last iteration's metrics also
include later sampled prefixes and minibatch policy changes.

The random teacher spreads probability over all 19 IDs. At the default
`--top-k 16`, moving probability into the selected set can reduce the combined
objective while increasing full-vocabulary reverse KL. Run with `--top-k 19`
to isolate the effect of truncation. This synthetic check makes no claim about
the paper's reasoning benchmarks.
