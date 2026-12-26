# Trajectory-Aware Policy Optimization (TAPO)

[Cai et al., 2026](https://arxiv.org/pdf/2610.13020v2) use the likelihood
ratio of every generated prefix to weight the action at its end. The
[standalone loss](../src/coai/rl/grouped/advanced_policy.py) needs sampled
log probabilities, group advantages and a mask. It requires no teacher or
critic.

## Train a CoAI decoder

Run `python examples/advanced_policy.py` with the package installed or
`src` on `PYTHONPATH`. The [CPU example](../examples/advanced_policy.py)
samples eight completions per prompt, scores final-token parity and takes
two optimizer steps on the same frozen rollout. The first step starts at
unit ratios. The second rescores the sampled actions after the policy changes.

```python
import torch
from coai import CausalLM, CoAIConfig
from coai.rl import GRPOConfig, GRPOTrainer
from coai.rl.grouped.advanced_policy import tapo_loss
from coai.rl.rollout import evaluate_actions

def reward(prompts, responses, mask):
    """Score a response by whether its last sampled token matches prompt parity."""
    last = responses.gather(1, mask.sum(1, keepdim=True) - 1).squeeze(1)
    return (last % 2 == prompts[:, -1] % 2).float()

torch.manual_seed(31)
# Keep dropout disabled during sampling and rescoring. Autograd stays on.
actor = CausalLM(CoAIConfig(32, dim=16, heads=2, hidden_dim=32, layers=1)).eval()
optimizer = torch.optim.AdamW(actor.parameters(), lr=3e-4)
sampling = GRPOConfig(group_size=8, max_new_tokens=8, eos_token_id=0)
collector = GRPOTrainer(actor, optimizer, sampling)
prompts = torch.tensor([[1, 2, 3], [4, 5, 6]])
batch = collector.collect(prompts, reward, generator=torch.Generator().manual_seed(17))

# Use the same actor and sampling temperature as collector.collect().
actor.eval()
optimizer.zero_grad(set_to_none=True)
current, _, _ = evaluate_actions(
    actor, batch.tokens, batch.prompt_length, sampling.temperature, mask=batch.mask,
)
result = tapo_loss(current, batch.old_log_probs, batch.advantages, batch.mask)
result.loss.backward()
optimizer.step()
```

Use `GRPOTrainer.collect` for sampling and prompt-local standardization.
Call `tapo_loss` directly for optimization. The trainer's `update` and
`step` methods use their configured objectives. No registry changes are
required for this example.

## Objective and conventions

- Pass floating-point `current` and `behavior` sampled log probabilities of
  shape `[responses, actions]` and a boolean `mask` on the same device.
  Include the first EOS and exclude padding, prompt and observation tokens.
  Each row must contain a valid action. Keep the complete prefix in order.
- Pass `advantages` of shape `[responses]` or `[responses, actions]`.
  The paper uses one standardized reward per completion, repeated over
  actions. Compute it within each prompt group before shuffling responses.
  Token-specific advantages are also accepted as an extension.
- Each valid action increments $t$ by one. For current and behavior log
  probabilities $s_t$ and $b_t$, the inclusive prefix ratio in Eq. (9) is
  $w_t=\exp(\sum_{i=1}^{t}(s_i-b_i)/t)$. Masked positions contribute
  neither values nor counts, even with nonfinite padding.

Equation (13) interpolates each width $e$ independently using
$e_t=e_{\min}+(e_{\max}-e_{\min})(t^{-1/2}-T^{-1/2})/(1-T^{-1/2})$.
Both widths start at 0.2. The lower width ends at 0.0003 and the upper at
0.0004. By default $T$ counts valid actions in that response. For $T=1$
the first width applies. Set `TAPOConfig(horizon=...)` to use a common
rollout horizon at least as long as every valid response.

With stop-gradient $\mathrm{sg}$, define
$r_t=\mathrm{sg}(w_t)\exp(s_t-\mathrm{sg}(s_t))$.
The loss averages the following terms within each response and then across
responses, as in Eq. (14) for equal-size groups.

$$
-\min\left(r_t A_t,\ \mathrm{clip}(r_t,1-e_t^l,1+e_t^h) A_t\right)
$$

Equation (15) gives $\partial r_t/\partial s_t=w_t$ and zero derivatives
with respect to earlier input scores. Behavior scores and advantages
receive no gradients. The returned `PolicyObjective.clip_fraction` is the
detached fraction of valid prefixes outside the dynamic interval, including
those whose advantage sign leaves the gradient active.

## Scope and verification

`TAPOConfig(per_sequence=False, dual_clip=True)` selects the token mean
and additional bounds reported in Section 4.1. The implementation applies
[0.5, 10] to the selected surrogate ratio after the sign-dependent clipping
decision. The paper lists these experimental bounds separately from Eq. (14).
The example uses this setting with a tiny model and synthetic data.
It does not reproduce the paper's distributed training or benchmark scores.

The loss computes in FP32, or FP64 for FP64 current scores. It selects the
active branch in log space before exponentiation. An unbounded active
ratio that overflows raises `FloatingPointError`. No KL, entropy bonus or
reward shaping is added.

Run `python -m pytest -q tests/rl/test_advanced_policy.py` for a scalar
product reference, analytical gradient checks, mask and error cases, and
a two-step CoAI rollout test.
