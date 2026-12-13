# Packed inference and reference-ViT training

## Choose the computation by input format

| Entry point in [coai.kernels](../src/coai/kernels/__init__.py) | Input | Computation and gradients |
| --- | --- | --- |
| `pack_mxfp4` | FP32, FP16 or BF16 with final width divisible by 32 | Signed E2M1, one E8M0 scale per group, round-to-nearest-even. Quantization is detached |
| `unpack_mxfp4` | Blocks and scales | Tiled conversion to the requested floating dtype |
| `mxfp4_linear`, `MXFP4Linear` | Floating activations and packed weights | FP32 accumulation. First-order input and optional bias gradients |
| `PackedExperts` | Floating activations, routes and packed gate/up and down matrices | Frozen inference. Fused clipping, shifted SwiGLU and ordered top-k reduction |
| `mxfp4_mm` | Two packed operands | FP32 output. Native CUDA requires SM120 and a compiler supporting SM120a |
| `layer_norm`, `enable_cuda_layer_norm` | One affine feature axis | FP32 statistics and reductions. First-order gradients for input, weight and bias |

Functional APIs default to `backend="torch"`. The reusable packed modules default to CUDA.
The [format](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
stores 32 values in 16 bytes plus one scale byte. A zero block uses unit
scale. The first value occupies the low nibble. The importer rejects
exponent 255. The checked functional interfaces synchronize for validation.
Reusable modules cache scale checks by tensor identity, address and version.
Avoid unsignaled external writes to these buffers. Inference tensors without
version counters are rechecked on every call.

```python
import torch
from coai.kernels import MXFP4Linear, pack_mxfp4, mxfp4_mm

# This example uses CPU. Select cuda for both device and backend on a GPU.
weight = torch.randn(128, 96)
x = torch.randn(17, 96, requires_grad=True)
blocks, scales = pack_mxfp4(weight)
projection = MXFP4Linear(blocks, scales, backend="torch")
projection(x).square().mean().backward()

# Quantize the input explicitly only when both operands should be FP4.
a, sa = pack_mxfp4(x)
y = mxfp4_mm(a, sa, blocks, scales)
assert y.shape == (17, 128)
```

The [floating-input kernel](../src/coai/kernels/cuda/mxfp4.cu) decodes weights
in registers. Automatic dispatch uses FP16/BF16 m16n8k16 instructions on
SM80+ for at least eight input rows. Small batches and FP32 use a warp
per output dot product. Explicit `algorithm="mma"` rejects unsupported inputs.
The [two-packed-input kernel](../src/coai/kernels/cuda/mxfp4_sm120.cu) uses
[block-scaled m16n8k64](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
and pads an incomplete K tile with zero codes and unit scales. This path is
isolated from the ordinary NVRTC module and rejects other devices.
The CUDA tests perform numerical comparisons on SM120 when available.
Offline assembly alone provides no numerical or performance evidence.

## Load a local GPT-OSS decoder

```python
import torch
from coai import GptOssForCausalLM

model = GptOssForCausalLM.from_checkpoint(
    "local-gpt-oss", device="cuda", dtype=torch.bfloat16,
    packed_backend="cuda", experts_per_read=2,
)
with torch.inference_mode():
    ids = torch.tensor([[1, 2, 3]], device="cuda")
    routes = []
    logits = model(ids, routes=routes)
    last, cache = model.prefill(ids, chunk_size=2)
    next_logits, cache = model.decode(last.argmax(-1, keepdim=True), cache)
```

Use a directory with `config.json` and the associated SafeTensors shards.
Both the [original](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py)
and Transformers layouts are supported. A storage-free model validates all
names and shapes before allocating weights. Packed mode requires both
matrices of every expert in MXFP4. All layers remain resident on one device.
The expert chunk size limits loading temporaries. The default floating
loader remains available for training. `packed_backend="torch"` provides
a slower oracle that expands selected experts.

The CUDA router keeps floating activations and FP32 routing probabilities.
Each token writes one hidden vector per selected expert. The down kernel
reduces in slot order. It uses FP32 gate math and rounds the hidden vector
once, which can differ from rounding every stage separately. CUDA graph
capture requires warm-up, ordinary versioned buffers and the device
`from_topk` path. Explicit external route arrays are range checked on the host.

## Local weight checks

```sh
python -m pip install -e ".[reference]"
python tools/verify_published.py gpt1 ijepa --download
python tools/verify_published.py oss20 oss120 --download
```

The [input manifest](../tools/checkpoint_inputs.py) pins revisions.
The full GPT-1 and I-JEPA files occupy about 3 GB together. The GPT-OSS
checks fetch shard metadata and about 53 MB of expert data. Remove
`--download` to reuse `dist/validation-014` offline. Model files are excluded
from the distribution. The [import functions](../src/coai/components/transformers_checkpoint.py)
reuse caller storage except where ViT projections must be fused.

| Validation run | Scope | Relative L2 error |
| --- | --- | --- |
| [OpenAI GPT](https://huggingface.co/openai-community/openai-gpt) | Complete backbone, 2 × 64 positions, final hidden state against Transformers 4.57.3 | 9.48e-7 |
| [I-JEPA ViT-H/14](https://huggingface.co/facebook/ijepa_vith14_1k) | Complete encoder, one synthetic 224 × 224 image, all 256 patch outputs against Transformers 4.57.3 | 1.55e-6 |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | 459 tensor headers, layer 0 experts 0 and 1, 19 input rows, routed output against explicit unpacking | 2.14e-6 |
| [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) | 687 tensor headers, same sampling protocol | 1.41e-5 |

The CPU comparisons used FP32. The expert checks used BF16 inputs on an
RTX 3060 Laptop GPU with PyTorch 2.5.1+cu121. The range requests check
the index and shard lengths. They cannot verify the rest of each shard's
contents. The expert tests do not run either whole GPT-OSS decoder.

A warmed-up projection of 19 rows through the sampled 20B gate/up matrix
took about 0.51 ms packed, 0.23 ms with pre-expanded resident BF16 weights
and 37.9 ms when the eager reference unpacked on every call. These CUDA
event averages cover a single projection on this machine. Prefer resident
dense weights for latency when memory permits. Re-run the tool for a local
measurement. Compilation and downloads are excluded.

## Check the Meta V-JEPA training archive

Use the [ViT-L/16 checkpoint](https://github.com/facebookresearch/jepa)
and [published configuration](https://github.com/facebookresearch/jepa/blob/main/configs/pretrain/vitl16.yaml).
The [verification script](../tools/verify_vjepa.py) reads the local archive
with memory mapping and `weights_only=True`. It checks a SHA-256 recorded
from the downloaded artifact. That hash is a local reproducibility record.

```sh
python tools/verify_vjepa.py dist/validation-014/vitl16.pth.tar --device cuda
```

The release contains 293 online tensors, 293 target tensors and 153
predictor tensors. Its fixed teacher coordinates differ from the analytic
formula by up to 6.73e-5. Select `reference_vit=True`, `uniform_power=True`
and `fixed_grid=(8, 14, 14)` to validate and store all three released tables.
The fixed-grid path rejects incompatible clips. Omitting the grid retains
the previous dynamic position behavior and serialization layout.

One synthetic clip with 16 frames of 224 × 224 pixels exercised both mask
tokens. Predictions had shape [1, 392, 1024]. Replacing 123 LayerNorm
modules with the CUDA implementation yielded relative L2 errors of
1.38e-6 for targets and 6.45e-7 for predictions against CoAI's PyTorch
path. This is a backend comparison on published weights. The source
optimizer and training loop were outside this check.

## Resume a JEPA training run

```sh
python examples/train_reference_jepa.py --family image --backend cuda --steps 6 --stop-at 3 --checkpoint dist/image.pt
python examples/train_reference_jepa.py --family image --backend cuda --steps 6 --resume --checkpoint dist/image.pt
python examples/train_reference_jepa.py --family video --backend cuda --steps 6
```

The [example](../examples/train_reference_jepa.py) selects `reference_vit=True`
explicitly, preserving old configuration defaults. It replaces eligible
affine child norms and applies CoAI AdamW, multi-block masking, gradient
clipping and one teacher update per successful step. Replace norms before
adding module hooks or distributed wrappers. Parameter identities are
preserved. Choose `--backend torch` for CPU. Supply `--data local.safetensors`
with normalized `pixels` in [B,C,H,W] or [B,T,C,H,W] order. Complete batches
repeat sequentially. Keep the file and batch size unchanged across restarts.

The six-step smoke run uses synthetic inputs. Both families reproduced all
training state exactly after a split at step three on the test GPU. This
does not establish training quality on ImageNet or a video dataset.

## Device checks

```sh
python tools/compile_sm120.py
python -m pytest -q tests/kernels/test_packed_training.py tests/models/test_reference_import.py tests/models/test_openai_archives.py
compute-sanitizer --tool memcheck --error-exitcode 73 python -m pytest -q tests/kernels/test_packed_training.py
compute-sanitizer --tool synccheck --error-exitcode 73 python -m pytest -q tests/kernels/test_packed_training.py
```

An independent NVRTC installation can be selected for offline compilation
with `--library PATH_TO_NVRTC`. The bundled [runtime](../src/coai/kernels/cuda/runtime.py)
uses PyTorch's active stream, retains temporary tensors on that stream and
binds the primary context when a worker thread has none. SM120a assembly
was verified with NVRTC 12.9. Hardware execution on SM120 remains unverified.
