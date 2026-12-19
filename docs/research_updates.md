# Attention direction, predictive learning and policy updates

[🏠 CoAI](../README.md) · [📚 Model sources](modeling.md) · [🧪 Offline example](../examples/research_updates.py) · [🗂 Algorithm index](lineages.md)

Run from the source checkout after installing the package. The example uses
synthetic data, small random models and one optimizer step per objective.

```sh
python examples/research_updates.py
python examples/research_updates.py --device cuda
coai-models --series rl --json
```

## Choose the visibility rule first

A causal mask permits key positions through the current query position.
The language model predicts the *next* token by shifting labels. Removing
the diagonal would hide the current input as well. Autoregressive generation
repeats prediction, selection and append. Reusing KV changes computation
cost and requires the same visibility and positions as teacher forcing.

| Module in `coai.nn.attention` | What one query can read | State boundary |
| --- | --- | --- |
| [CausalAttention](../src/coai/nn/attention/causal/dense.py) | Current and previous projected keys | Caller supplies the full keys |
| [AutoregressiveAttention](../src/coai/nn/attention/autoregressive/append.py) | Earlier cached keys and its causal suffix | Projected Q/K/V, optional layer cache |
| [AutoregressiveSelfAttention](../src/coai/nn/attention/autoregressive/layer.py) | Causal keys with padding-aware rotary positions | `prefill`, `step`, `state.select` for beam ancestry |
| [BidirectionalAttention](../src/coai/nn/attention/bidirectional/dense.py) | Both directions, optionally within a window or document run | Recompute on context edits |
| [PreDiffAttention](../src/coai/nn/attention/bidirectional/hybrid.py) | Causal prompt, full prompt and target for denoising queries | Full projected input, no implicit KV reuse |
| [BlockDiffusionAttention](../src/coai/nn/attention/bidirectional/block.py) | Noisy peers and earlier clean blocks for noisy queries | Only completed clean blocks may be cached |
| [clip_causal_mask](../src/coai/nn/attention/bidirectional/hybrid.py) | All valid keys in the same clip and previous clips | Use chronological segment IDs |

With two prompt tokens and three targets, the rows of the
[PreDiff-LM](https://arxiv.org/abs/2607.25157) mask read
`10000, 11000, 11111, 11111, 11111`. A prefix LM instead reads
`11000, 11000, 11100, 11110, 11111`. The implementations use True for
visible entries. Left padding does not consume logical prompt length.

```python
import torch
from coai.nn.attention import AutoregressiveSelfAttention, prediff_mask

layer = AutoregressiveSelfAttention(dim=64, heads=4, kv_heads=2)
x = torch.randn(2, 5, 64)
prefix, cache = layer.prefill(x[:, :4])
last, next_cache = layer.step(x[:, 4:], cache)
torch.testing.assert_close(torch.cat((prefix, last), 1), layer(x))
print(prediff_mask(torch.ones(1, 5, dtype=torch.bool), torch.tensor([2]))[0, 0].int())
```

## Model factories and data contracts

| Config | Task and input | Reference and scope |
| --- | --- | --- |
| `ModernBertConfig` | `AutoModelForMaskedLM`, int64 tokens, same-position labels with -100 ignored | [ModernBERT](https://arxiv.org/abs/2412.13663), alternating local/global rotary layers, GeGLU and selective logits |
| `BD3LMConfig` | `AutoModelForMaskedLM`, clean text with reserved mask ID, `generate` for suffixes | [Block Diffusion](https://arxiv.org/abs/2503.09573), paired noisy/clean training, randomized unmasking and clean prefix reuse |
| `MJEPAConfig` | `AutoModelForPreTraining`, aligned audio spectrograms [B,1,F,T] and video [B,T,C,H,W] | [MJEPA](https://arxiv.org/abs/2606.25225), three within-mode losses and six directed cross-mode losses with both inputs |
| `PJEPAConfig` | `AutoModelForPreTraining`, frame features [B,T,C] or patches [B,T,P,C], integer segments [B,T] and optional validity | [P-JEPA](https://arxiv.org/abs/2606.23256), clip-causal context, token-causal predictor, two-axis rotary embeddings and masked L1 |
| `JiTConfig` | `AutoModelForImageGeneration`, image batch [B,C,H,W], optional class IDs | [JiT](https://arxiv.org/abs/2511.13720), bottleneck patch stem, image prediction, velocity loss and Euler/Heun sampling |

Use `AutoModel.from_config(config)` for each backbone. The task heads use the
same local `save_pretrained` and `from_pretrained` contract as other families.
Model sizes, masks and sampling schedules are configurable research defaults.
Public checkpoints and benchmark scores have not been validated for these families.

For JEPA training, call `update_teacher()` after a successful optimizer step.
Pass explicit masks for structured MJEPA targets. Inputs must be synchronized
before patching. P-JEPA accepts precomputed features and requires known clip
boundaries. Its spatial mean is parameter-free. An optional supervised
[ActionPooler](gpt_jepa.md) learns the frame features from patch windows.

## Diffusion conventions

For discrete text denoising, see [LLaDA and BD3-LM training](masked_diffusion.md).
The same selected-row objective supports both normalization rules and a bounded vocabulary tile.

| Path | First state | Prediction and update |
| --- | --- | --- |
| [DDPM / DDIM](../src/coai/components/diffusion/schedules.py) | Noisy discrete step | Reconstruct with the schedule's prediction parameterization |
| [EDM](../src/coai/components/diffusion/continuous.py) | Large noise scale | Integrate toward zero noise |
| [JiT](../src/coai/models/diffusion_models/jit/modeling_jit.py) | Noise at t=0 | Predict clean pixels, use (prediction - state) / max(1 - t, epsilon), advance toward 1 |
| [MeanFlow](../src/coai/components/diffusion/meanflow.py) | Noise at t=1 | Predict interval velocity, subtract (t - r) times velocity toward r=0 |

Train separate weights for pixel and interval objectives. Use `loss` with
`sample`, or `meanflow_loss` with `meanflow_sample`. The interval path
requires a forward-mode differentiable network. The JVP holds r fixed.
[MeanFlow](https://arxiv.org/abs/2505.13447) uses the conditional velocity
as the tangent. The boundary variant of [improved MeanFlow](https://arxiv.org/abs/2512.02012)
uses the model's instantaneous estimate. The derivative target is detached.
The test suite checks this identity with a field whose partial derivatives
are known. It also compares dense and tiled block attention gradients and
checks that editing a clean target cannot change its own noisy prediction.

## On-policy distillation

The [trainers](../src/coai/rl/distillation/trainer.py) sample from the student
and rescore the same responses at aligned next-token offsets. Both models
must use the same token IDs. Supply dense, equal-length prefixes within each
batch. Teacher prefixes may have a different length from student prefixes.
EOS remains in the loss. Positions after EOS are ignored.

- `OPDTrainer(student, teacher, optimizer, config)` requires disjoint model parameters.
- `OPSDTrainer(student, optimizer, config)` uses the current student under
  no-grad with a privileged prefix. Supply it only to `teacher_prompts`.
- `OPDConfig(method=...)` supports `forward_kl`, `reverse_kl`, `jsd`,
  `sampled`, `vopd` and `beta_opsd`. The last three are score-function
  surrogates. Track the reported reverse KL separately from surrogate loss.
- `chunk_size` bounds divergence work on selected tokens. The model forward
  produces vocabulary logits by default. Set `vocab_chunk_size` to enable
  [feature-level, tiled distillation](distillation.md) across all six methods.
  The trainers use synchronous sampling.
  A tokenizer, remote teacher server and asynchronous rollout queue are outside this API.

See [GKD](https://arxiv.org/abs/2306.13649), [OPSD](https://arxiv.org/abs/2601.18734),
[vOPD](https://arxiv.org/abs/2605.07865) and [β-OPSD](https://arxiv.org/abs/2607.28582).
The [loss tests](../tests/rl/test_distillation.py) compare scores, gradients,
teacher isolation and different prefix lengths.

## Reinforcement learning entry points

Import these symbols from `coai.rl`. Use `coai.list_lineage("rl")` for
the paper link and Python symbol of each indexed mechanism.

| Work | Code and integration boundary |
| --- | --- |
| DQN, DDPG, SAC, TRPO | `dqn_loss`, `ControlTrainer` with `algorithm="ddpg"` or `"sac"`, categorical `trpo_step` with conjugate gradients and KL line search |
| PPO, GRPO, DAPO, GSPO, DPO | Existing [trainer and preference APIs](policy.md) |
| GDPO, GFPO, STAPO | `GRPOConfig.reward_weights` for multiple channels, `sample_size` for shortest-response filtering, `stapo_probability` for token filtering with token reduction |
| GMPO | `GRPOConfig(loss_type="gmpo")` |
| [Jin et al. DGPO](https://arxiv.org/abs/2605.03327v1) | `distribution_guidance` or `dgpo_temperature` with a reference policy. Vocabulary distance and entropy set token weights |
| [Fu et al. DGPO](https://arxiv.org/abs/2603.14389) | `loss_type="bilateral_dgpo"` for bilateral gradient decay |
| [Luo et al. DGPO](https://arxiv.org/abs/2510.08425) | `diffusion_dgpo_loss` on signed group-relative denoising errors |
| ARPO | `arpo_shared_credit` for supplied rollout trees. Tool execution and branching are external |
| T-PPO, VAPO | `reasoning_targets` for truncation masks, terminal bootstrapping and separate advantage traces |
| DVPO | Fit `dvpo_value_loss` offline, freeze the Q model, compute `dvpo_advantages` before minibatching and optimize `dvpo_policy_loss` |
| DPPO, DIPOLE, RLDT | [Diffusion policy functions](../src/coai/rl/diffusion.py) for denoising-chain ratios, dichotomous regression and particle transport. Callers provide trajectories or scores |

These are scoped algorithm implementations. A loss function does not
include a distributed actor system, data pipeline or environment-specific
training recipe. See [numerical examples](../tests/rl/test_research_updates.py)
for concrete tensor shapes and gradient boundaries.
