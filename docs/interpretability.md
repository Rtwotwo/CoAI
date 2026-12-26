# Sparse features on local GPT-OSS activations

Run the [example](../examples/interpretability.py) from the repository root with PyTorch and `src` on the Python path.

```powershell
$env:PYTHONPATH = 'src'
$env:OMP_NUM_THREADS = '1'
python examples/interpretability.py
```

The example freezes a randomly initialized three-layer `GptOssForCausalLM`, collects its actual residuals and expert outputs, then fits two dictionaries. It measures training reconstruction error and intervenes on a separate prompt. The final assertion compares the original and restored logits bit for bit. Everything runs locally on CPU without checkpoints, Transformers, or service calls. The results illustrate the published architectures. They provide no evidence about private Claude or GPT internals or the semantics of trained features.

## Collecting a batch

```python
import torch

from coai.models.language.gpt_oss import GptOssConfig, GptOssForCausalLM
from coai.nn.interpretability import (
    CrossLayerTranscoder, TopKSparseAutoencoder, capture_mlp_activations,
    replace_mlps, feature_attributions, ablate_sae_features,
)

config = GptOssConfig(
    vocab_size=48, hidden_size=16, intermediate_size=24, num_hidden_layers=3,
    num_attention_heads=4, num_key_value_heads=2, head_dim=4,
    num_local_experts=4, num_experts_per_tok=2,
)
model = GptOssForCausalLM(config).eval().requires_grad_(False)
tokens = torch.randint(config.vocab_size, (4, 12))
inputs, targets = capture_mlp_activations(model, tokens)
```

For tokens shaped `[batch, time]`, each detached tensor has shape `[batch, time, layers, d_model]`. In the local GPT-OSS block, the residual after attention enters `post_attention_layernorm`. Its **input** is the CLT read. The routed output of `mlp` before adding the residual is the target. Capture runs the backbone and skips the vocabulary projection. Use unpadded batches or select valid rows before calibration and training.

## Cross-layer transcoder

[Anthropic's methods and implementation details](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) define one encoder per source layer and a separate decoder for each same-layer or later write. The [implementation](../src/coai/nn/interpretability/clt.py) stores exactly `L(L+1)/2` bias-free decoder blocks. Each position is processed independently.

```python
clt = CrossLayerTranscoder(model.config.hidden_size, model.config.num_hidden_layers, 48)
clt.calibrate_([(inputs, targets)])
optimizer = torch.optim.Adam(clt.parameters(), lr=0.008)
steps = 20
for step in range(steps):
    progress = step / (steps - 1)
    terms = clt.loss(inputs, targets, sparsity_weight=0.02 * progress, tanh_scale=1.0)
    optimizer.zero_grad(set_to_none=True)
    terms.loss.backward()
    optimizer.step()
```

Use the same device and floating type for the dictionaries and the activations. The example's feature counts, learning rate, and final sparsity coefficient are small-run choices.

- **Calibration.** Supply an iterable of training batches to `calibrate_`. It computes separate scalar RMS values for each input layer and each target layer, weighted by token count. This follows the [scalar normalization convention](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) that gives mean squared vector length `d_model`. An all-zero layer uses scale one. Scales default to one, persist in the state dict, and remain fixed during forward passes. A token cannot change another token's scale.
- **Encoding.** Divide the input by its layer RMS, then apply the encoder. For preactivation `h`, JumpReLU returns `h` when `h > theta` and zero otherwise. Each positive threshold starts at 0.03 and is learned in log space. The rectangular estimator uses [the JumpReLU threshold rule](https://arxiv.org/abs/2407.14435) with bandwidth 1.0. To implement Anthropic's extension to the encoder, the training derivative adds `theta / bandwidth` to the hard input derivative inside the centered window and subtracts that amount from the threshold derivative. Evaluation uses the hard derivative.
- **Reconstruction.** At layer `t`, sum the writes from sources `s <= t`. The reconstruction loss sums squared errors against normalized targets over layers and channels, then averages over tokens. `decode`, `decode_layer`, and `clt(inputs)` return predictions in the original model units.
- **Sparsity.** For each feature amplitude `a`, let `r` be the Euclidean norm of its concatenated outgoing decoder vectors across all destination layers. The penalty sums `tanh(tanh_scale * r * a)` over features and layers and averages over tokens. Both the decoder norms and the amplitudes receive gradients. Ramp `sparsity_weight` linearly during training. The optional `preactivation_weight` multiplies the sum of `relu(-h)` and defaults to zero. The loss result exposes each unweighted term separately.

### Replacement and attribution

```python
clt.eval()
with replace_mlps(model, clt) as features:
    logits = model(tokens)
token_id = logits[0, -1].argmax()
attribution = feature_attributions(logits[0, -1, token_id], features)
```

The [hooks](../src/coai/nn/interpretability/hooks.py) read the live residual as each block runs. Changes at an early layer affect later encodings. The original expert computation still runs, including routing diagnostics. Each hook substitutes only the tensor written into the residual. The list retains one forward's feature tensors. Compute gradients before another forward in that scope. Use an ordinary gradient-enabled pass with trainable CLT parameters for attribution.

`feature_attributions` returns activation times gradient for a scalar, shaped `[batch, time, layers, features]`. It includes indirect effects through later features and consumes the graph. For an exact decomposition of one predicted write, `clt.contributions(s, t, features[s], direction)` returns the signed per-feature projections. Sum over features and all sources through `t` to recover the dot product of the prediction with the direction.

To isolate an edit from baseline reconstruction error, compute fixed errors **on the same clean prompt** and reuse them with a feature edit. Here the edit removes feature 7 at layer 0 from all its outgoing writes.

```python
errors = (targets - clt(inputs)).detach()

def edit(layer, a):
    if layer == 0:
        a = a.clone()
        a[..., 7] = 0
    return a

with replace_mlps(model, clt, errors=errors, edit=edit):
    edited_logits = model(tokens)
```

Without an edit, fixed errors recover the clean activations up to rounding. Attention patterns and normalization denominators remain live. These sensitivities differ from direct edges in Anthropic's full frozen-attention attribution graph. Use the hook contexts for sequential, eager forwards on one model at a time. They remove their own handles on normal and exceptional exit.

## Top-k sparse autoencoder

The [SAE](../src/coai/nn/interpretability/sae.py) follows OpenAI's [model](https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/model.py), [training code](https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/train.py) and [AuxK normalization](https://github.com/openai/sparse_autoencoder/blob/main/sparse_autoencoder/kernels.py).

```python
writes = targets[..., 0, :]
sae = TopKSparseAutoencoder(model.config.hidden_size, 64, k=6, aux_k=8)
sae.initialize_from_data_(writes)
optimizer = torch.optim.Adam(sae.parameters(), lr=0.003)
optimizer.zero_grad(set_to_none=True)
sae.loss(writes).loss.backward()
optimizer.step()
sae.normalize_decoder_()
```

1. The default `standard` preprocessing subtracts each token's channel mean and divides by sample standard deviation plus `1e-5`. Decoding restores the original standard deviation and mean. The [paper](https://arxiv.org/abs/2406.04093) uses centered unit length, selectable with `normalization="unit"`. Use `"none"` for preprocessed inputs. The optional data initialization estimates the shared bias with geometric median iterations and sets a fixed inverse channel-variance scale for the main MSE.
2. Subtract the shared bias, project with the encoder, add the latent bias, select the largest `k` scores, then apply ReLU. Negative selected scores contribute zero. Decoder columns start parallel to encoder rows and train independently. Differentiable unit normalization projects out radial gradients. Call `normalize_decoder_()` after optimizer steps to keep the stored columns at unit length.
3. Only training-mode `loss` calls update the persistent inactivity counters. A main slot above `1e-3` anywhere in a batch resets its feature's counter. Other counters advance by that batch's token count. The default dead budget is ten million tokens. The demo lowers it to exercise AuxK. Evaluation, encoding, and ordinary forwards leave counters unchanged.
4. AuxK selects up to `aux_k` dead features per token to reconstruct the detached main residual. The shared bias cancels in the forward error while retaining its decoder gradient. Divide auxiliary MSE by the mean channel variance of the residual across tokens. For a constant residual use unscaled MSE. An empty dead pool or zero budget yields zero auxiliary loss. The default auxiliary coefficient is `1/32`.

Intervene on the branch used in training. The hook subtracts feature 7's model-space write and preserves the other features, shared bias, token mean, and unexplained error.

```python
with ablate_sae_features(model.model.layers[0].mlp, sae.eval(), [7]):
    ablated_logits = model(tokens)
```

### Memory bounds

Stream calibration batches and fit on token minibatches. With width `D`, layers `L`, and features per layer `F`, CLT decoder storage is `D * F * L * (L+1) / 2` parameters. Choose small feature counts for CPU work. The implementation reduces norms per block and sums writes without a per-token source-by-destination tensor. Tracing keeps the current forward's feature tensors until released.

For the SAE, `feature_chunk_size` bounds each score block. Running top-k selection and weighted embedding bags avoid a dense output code and an explicit token-by-slot-by-width gather. Equal scores may select different tied indices across chunk sizes. Backward saves the final selected indices and multiplies sparse score gradients by the dictionary or input to compute the two linear gradients. The selected slots scale with the token count times `k + aux_k`. Dictionary weights and optimizer state still scale with `D * F`. Use a bounded representative sample for median initialization.
