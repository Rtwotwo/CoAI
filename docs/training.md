# Training and composition

The [size and training guide](recipes.md) brings these components together.
Use it to inspect public model dimensions, train on JSONL, continue a run
or supervise the text output of a visual model.

## Expert routing

The decoder can mix dense early FFNs with later expert blocks. Use
`dense_layers` for the dense prefix, `hidden_dim` for its intermediate
width, and `expert_hidden_dim` for each expert. `shared_expert=True` adds
one always-on FFN. The shared expert is not part of the routed top-k budget.

```python
from coai import CausalLM, DecoderConfig
from coai.nn import RouterConfig
from coai.optim import build_optimizer, warmup_cosine

config = DecoderConfig(
    vocab_size=512, dim=128, heads=8, kv_heads=2, hidden_dim=384,
    layers=4, patterns=("window", "nsa", "kda", "mla"), window=16,
    block_size=8, top_k=2, delta_chunk_size=16, latent_rank=32,
    dense_layers=1, experts=8, active_experts=2, expert_hidden_dim=96,
    shared_expert=True,
    routing=RouterConfig(scoring="sigmoid", groups=4, selected_groups=2, group_topk=2),
)
model = CausalLM(config)
optimizer = build_optimizer(model, "muon", lr=3e-4, matrix_lr=0.003)
schedule = warmup_cosine(optimizer, total_steps=1000, warmup_steps=50, min_ratio=0.1)
```

For each token the router scores every expert in FP32. The optional group filter
ranks groups by the sum of their strongest scores. It selects experts using
corrected scores but combines their outputs with the original probabilities.
With one selected expert, the probability is not renormalized to one; otherwise
the policy gradient through the mixing weight would disappear.

- `model.loss(tokens, balance_coef=0.01, z_coef=1e-4)` adds mean router
  balance and squared log-partition penalties. Statistics include all input
  positions, even those with ignored targets. Use unpadded batches for routing.
- For explicit load correction set a positive `bias_rate`, request
  `diagnostics=[]` and aggregate counts before calling each router's
  `update_bias`. Do not update during recomputation or decoding. See
  [the six-step example](../examples/train_moe.py).
- Diagnostics are ordered by stack pass and then expert block. They carry
  gradients for auxiliary losses; do not store full records across iterations.
- No token capacity limit is imposed. Idle experts can have missing gradients.

## Expert parallelism

Pass a live process group to `CausalLM(config, expert_group=group)` or
`MixtureOfExperts(..., group=group)`. Expert counts must divide the world size.
Each owner constructs only its contiguous expert shard. The dispatcher sends
variable token counts with all-to-all, applies the local experts and reverses
the exchange. Backpropagation swaps the split sizes for each communication.

All ranks must enter collectives in the same order. Use the same number of
forward/backward calls; avoid per-rank EOS stopping or dynamic update counts.
The caller initializes and synchronizes replicated weights (router, shared FFN
and trunk), aggregates load counts across ranks and manages sharded checkpoints.
Do not blindly average every parameter across the expert group: equal local
expert indices correspond to different global experts. This is an expert
dispatch primitive, not an end-to-end distributed trainer. Run
[expert_parallel.py](../examples/expert_parallel.py) for a two-rank CPU comparison.

## Optimizers and activations

| Interface | Intended use |
| --- | --- |
| `coai.optim.AdamW` | Two moments, bias correction and decoupled decay |
| `coai.optim.Adafactor` | Factored second moments and update RMS clipping; see [tuning](tuning.md) |
| `coai.optim.Lion` | One momentum buffer and signed updates |
| `coai.optim.Muon` | Orthogonalized matrix momentum; raw iterables must contain matrices |
| `build_optimizer(model, "muon")` | Matrix updates for hidden linear weights, AdamW for embeddings, final LM projection and other tensors |
| [Gram Newton-Schulz](gram_muon.md) | Optional `ns_backend="gram"` for Muon and NorMuon on rectangular matrices |
| `warmup_cosine` | One scheduler step **after** each optimizer step, not each microbatch |

All four implementations promote reduced-precision optimizer states to FP32.
For nested custom models, review the parameter groups; the automatic final-head
exclusion refers to the root model's `output` projection. No master parameter
copy or AMP loss scaler is created. The Muon iteration approximates a polar
factor and does not compute an exact SVD.

Pointwise choices are `relu`, `relu2`, `gelu`, `quick_gelu`, `silu`, `mish`,
`tanh`, `sigmoid`, `leaky_relu`, `elu` and `softplus`. Gated FFNs accept
`swiglu`, `geglu`, `reglu`, `glu` and `bilinear`. `activation_fn` returns
the nonlinearity alone, whereas `FeedForward` creates both input projections
for gated variants. The standalone `SwiGLU` expects concatenated gate and value.

## On-policy language training

[train_policy.py](../examples/train_policy.py) runs PPO and GRPO independently.
The input is an unpadded integer prompt matrix. A reward function receives
`(prompts, responses, mask)` and returns a vector of sequence scores. Prompt
rows are repeated for each GRPO group. The first EOS is included, but repeated
EOS after termination is ignored. Temperature must be positive, and the same
temperature is used for generation and action scoring.

1. Build a PPO `ActorCritic` **before** constructing its optimizer, or use
   the plain language model for critic-free GRPO.
2. Use `collect` to sample complete finite-horizon trajectories and detach
   behavior scores. PPO uses a final reward, zero terminal bootstrap and GAE.
   GRPO standardizes rewards independently for every prompt.
3. Call `update` once per rollout or use `step` for both operations. Multiple
   epochs and shuffled minibatches reuse the frozen behavior probabilities.
4. The optional reference KL requires an independent policy outside optimizer
   groups. `target_kl` instead stops further updates based on behavior drift.
   Inspect clip fraction, entropy, gradient norm and actual update count.

The trainers assume a single process, fixed policy architecture, and no
stochastic layers outside sampling. They do not implement asynchronous
rollouts, a reward model server, pretrained tokenizers or checkpoint storage.

## Other backbones

| Package entry in `coai.models` | Contract |
| --- | --- |
| `Encoder`, `Seq2SeqTransformer` | Continuous or integer sequences, boolean source validity and optional cross-attention |
| `RecurrentEncoder` | LSTM, peephole, coupled gates or GRU; state can be carried across chunks |
| `VisionTransformer`, `ResNet` | Image batches in channels-first layout |
| `DINOLoss`, `update_teacher` | Cross-view distillation and explicit teacher EMA |
| `PointEncoder` | Centered XYZ with optional extra features and masked mean pooling |
| `ContrastiveModel` | Image/text similarity and symmetric diagonal alignment |
| `QueryBridge`, `VisionLanguageModel` | Direct patch projection or learned visual queries for text conditioning |
| `ActionPredictor` | Offline fixed-horizon imitation loss; not a deployment controller |
| `DiffusionTransformer` | Adaptive normalization, velocity training and deterministic reverse steps |

These are independent implementations and do not load old model snapshots or
recreate third-party repositories. Image and point modules are research
baselines, not reproductions of entire vendor training pipelines.

## Algorithm references

- [DeepSeek-V3 MoE](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)
- [Muon](https://github.com/KellerJordan/Muon) and [Lion](https://github.com/google/automl/tree/master/lion)
- [GRPO objectives](https://huggingface.co/docs/trl/grpo_trainer)
- [DINO](https://github.com/facebookresearch/dino) and [DiT](https://github.com/facebookresearch/DiT)
