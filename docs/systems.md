# Inference, parallelism and numerical formats

The examples below use synthetic inputs and explicit numerical references.
They are intended to isolate mechanisms, not compare hardware throughput.

## Paged KV

```python
import torch
from coai import CausalLM, DecoderConfig
from coai.inference import PagedDecoder

model = CausalLM(DecoderConfig(64, dim=32, hidden_dim=64, heads=4, kv_heads=2, layers=2)).eval()
pool = PagedDecoder(model, page_size=4, capacity=16)
prompt = torch.tensor([[1, 5, 9, 3, 2]])
pool.append("root", prompt)
pool.fork("root", "alternative")
scores = pool.append("alternative", torch.tensor([[6, 7]]))
print(pool.length("root"), pool.length("alternative"), pool.live_bytes)
pool.release("alternative")
pool.release("root")
```

Each page owns KV storage for all logical layers, including repeated attention
and stack passes. The allocator shares immutable prefix pages. If a shared
tail is only partially full, the next writer first copies it. The page table
is published only after a successful forward. Allocation failure leaves the
previous request intact. Release every request explicitly.

The kernel computes online softmax over the physical pages rather than
concatenating history. Use dense rotary or NoPE projections at fixed precision
in evaluation mode. The paged implementation supplies its own attention path;
it is not a Flash SDPA kernel. Calls handle one sequence at a time. Do not
change model parameters or device, enable autocast, or concurrently mutate the
same pool. The pool retains a fixed allocation even when no requests are live.

- `live_bytes`: occupied physical page bytes, including partial tails.
- `reserved_bytes`: total allocated KV bytes, including free pages.
- `DecoderCache.nbytes`: logical state bytes of the separate dynamic cache API.

See [paged_decode.py](../examples/paged_decode.py) and the original
[PagedAttention paper](https://arxiv.org/abs/2309.06180).

## Parallel building blocks

Start with [distributed_training.py](../examples/distributed_training.py).
It creates a temporary file rendezvous, starts two Gloo ranks and compares
four separate computations to unsharded references. It does not configure
a multi-dimensional mesh or automatically distribute a complete decoder.

| Component | Rank input and output contract |
| --- | --- |
| TensorParallelFFN | Same inputs on each rank; local hidden channels, replicated reduced output |
| context_parallel_attention | Equal contiguous local time shards; output contains only local query rows |
| pipeline_backward | One sequential stage per rank; scalar mean loss and accumulated local gradients |
| ZeroStage1 | Equal initial parameters; different data shards; locally owned optimizer state |

**Tensor parallel.** Start from an identical FFN on all ranks. The up and
gate projections slice output channels, the down projection slices input
channels. The backward pass combines gradient contributions for the replicated
input. Do not average the already sharded weight gradients across this group.

**Context parallel.** KV shards are gathered in rank order. Local queries
observe globally causal positions and an optional local window. During
backward, contributions to each KV shard are reduced and returned to its
owner. This path materializes global KV; it is not a streaming ring exchange.

**Pipeline.** The reference fills all microbatches, then propagates gradients
in reverse order. All ranks supply the same batch length and microbatch count.
Use matching floating-point stage boundary shapes and device types. Set
input_shape on the receiving rank when the previous stage changes width.
The loss must be a scalar mean over equally weighted samples. Boundary
communication is synchronous. Stage modules should not share parameters.

**ZeRO-1.** The optimizer wrapper assigns complete parameter tensors to
owners, averages gradients, steps only the owner parameters and broadcasts
updates. Globally unused parameters are skipped. Each process must save its
own optimizer state for resume with the same rank ordering. It does not shard
the parameters or gradients and should not be combined with an additional
data-parallel gradient reduction. The FFN, context, pipeline and ZeRO examples
are separate experiments, not a claim of automatic composition.

References: [PyTorch tensor parallel](https://docs.pytorch.org/docs/stable/distributed.tensor.parallel.html),
[GPipe](https://arxiv.org/abs/1811.06965) and
[DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/stable/zero3.html).

## Calibration and FP8

```python
from copy import deepcopy
from coai.tuning import calibrate_linears

candidate = deepcopy(model)
report = calibrate_linears(
    candidate, torch.randint(64, (2, 32)), method="awq",
    targets=("query", "key", "value"), group_size=16,
)
print(report[0])
```

The helper collects a bounded number of activation rows per matching
projection. All candidates use the original activations. Replacement happens
after every selected projection succeeds. No layers are updated if an
unvisited projection has no samples. Select representative unpadded tokens;
random demo IDs do not establish quality on real data.

- **GPTQ:** damp the empirical input Gram matrix, factor its inverse and
  propagate each column's rounding error to unquantized columns. The natural
  column-order implementation stores a full quadratic matrix per active layer.
- **AWQ:** search activation-dependent power-law channel scales and retain the
  candidate with lowest local reconstruction error. The inverse scale is
  accounted for in the weight property. There is no inter-layer scale folding.
- **FP8:** store E4M3FN bytes and one FP32 scale per output row. The standalone
  FP8Linear converter also supports E5M2. Requires the chosen cast in PyTorch.

The INT4 paths pack two signed codes per byte. All three methods reconstruct
floating-point weights for computation. Stored bytes are not activation bytes
or peak allocation. This is not hardware FP8 training, an INT4 GEMM kernel
or a guarantee of improved latency. The [calibration example](../examples/calibration.py)
reports projection bytes and held-out logit error on independent copies.

Implementation references: [GPTQ](https://github.com/IST-DASLab/gptq/blob/main/gptq.py),
[AWQ](https://github.com/mit-han-lab/llm-awq/blob/main/awq/quantize/auto_scale.py)
and [PyTorch dtypes](https://docs.pytorch.org/docs/stable/tensor_attributes.html).

## Optional CUDA normalization

```sh
python examples/fused_norm.py
python examples/fused_norm.py --cuda
```

The first command runs the portable reference. The second explicitly builds
a local extension on first use. It requires CUDA-enabled PyTorch, a compatible
CUDA toolkit, C++ compiler, Ninja and a supported device. The native kernel
combines a residual add with RMSNorm and returns the intermediate sum as well
as normalized output. It handles contiguous FP32 rows with one 256-thread
block per row. The Python wrapper makes inputs contiguous if needed.

The extension is inference only. It is not imported or compiled by ordinary
CPU execution. Compiling the device source into PTX does not test linking
the PyTorch binding, launching it on a GPU or its numerical accuracy on GPU.
The existing Triton sliding window and Flash SDPA checks are independent.
