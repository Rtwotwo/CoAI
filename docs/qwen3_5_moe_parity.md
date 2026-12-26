# Qwen3.5 MoE image and video parity

The [offline suite](../tests/reference/test_qwen3_5_moe_vl_parity.py) compares CoAI with the [Transformers 5.5.4 implementation](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py). It uses randomly initialized CPU weights for numerical comparisons and PyTorch's `meta` device for the 35B-A3B checkpoint audit. The tests run without network access, pretrained weights, a tokenizer or remote model code.

## Run from PowerShell

Run inside the checkout with the CPU interpreter `$py` and the isolated `$target` directory from the [dense setup](qwen3_5_parity.md#run-from-powershell). The commands below reuse the existing installation. Only this Python process prepends the target and hides the optional media libraries. The geometry and header tests can run without Transformers. The other tests skip unless the imported version is exactly 5.5.4.

```powershell
Set-Location -LiteralPath (git rev-parse --show-toplevel)
$env:PYTHONPATH='src'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
$env:OMP_NUM_THREADS='1'
@'
import sys
sys.path.insert(0, sys.argv[1])
sys.modules["torchvision"] = sys.modules["librosa"] = sys.modules["torchaudio"] = None
import pytest
import torch
import transformers as hf

print(hf.__version__, hf.__file__, torch.__version__, torch.__file__)
assert hf.__version__ == "5.5.4"
raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", "tests/reference/test_qwen3_5_moe_vl_parity.py"]))
'@ | & $py - $target
```

## Numerical checks

The tied fixture has 208,188 parameters in 104 distinct tensors. Both models use FP32 and eager attention. The decoder has three Gated DeltaNet layers and one full-attention layer. Every layer routes to two of four experts and also uses a gated shared expert. Different widths for routed and shared experts (24 and 32) expose projection mix-ups.

- Two 27-token rows place a rectangular image and a four-frame video in opposite orders. The tests check the grids, modality IDs, merged image and video embeddings, all three rotary axes and the next positions 20 and 24.
- Transformers 5.5.4 records FP32 softmax probabilities in `router_logits`. Each layer returns one row per token with all four probabilities before top-k renormalization. The tests check those probabilities, the selected expert indices and the load-balancing loss on the prompt and one cached step. The 5.5.4 loss applies softmax again to the recorded probabilities.
- Hidden states and vocabulary logits are compared after loading the upstream weights strictly. A shared random projection of the logits checks gradients for every named parameter and both packed pixel tensors on the prompt and through a cached token. PyTorch's `allow_mutation_on_saved_tensors()` preserves the tensors needed for backward across upstream recurrent updates.
- A left-padded batch with three answer tokens in one row and one in the other checks the supervised loss. Both full projection and tiled cross entropy include the routing penalty. The tiled backward pass checks each parameter gradient against Transformers.
- Prefill, duplicated and reordered rows, and two single-token steps check logits and hybrid state. The [Transformers cache](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/cache_utils.py) retains four convolution samples. CoAI retains the last three needed for the next update. The tests also compare key and value tensors, recurrent memory, visibility masks and rotary cursors. A separate prefix test checks cold prefill, an exact hit and a changed final token in each row against fresh upstream runs. Greedy generation from a warm prefix checks four new text tokens with an untied head. The reference suppresses the same four reserved media IDs as CoAI.
- Both tied and untied checkpoints exercise the bare backbone, the conditional model and native save/reload. Negative cases cover inconsistent tied weights, a missing untied output head, unexpected keys and missing or incorrectly shaped packed expert weights.

## Official checkpoint audit

The [published config](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json) and [shard index](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/model.safetensors.index.json) are pinned to revision `2508b2437e382c605eb0fc52b83f5545960f6b4a`. The test constructs both models independently from that nested schema. The main model uses packed expert tensors. The multi-token prediction (MTP) head in the archive stores separate gate, up and down matrices per expert.

| Scope | Tensor names | Parameters |
| --- | ---: | ---: |
| Vision, decoder and LM head in Transformers 5.5.4 | 1,026 | 35,107,181,936 |
| MTP head | 785 | 844,640,768 |
| Complete archive | 1,811 | 35,951,822,704 |

The expected SHA-256 digests come from the 14 official SafeTensors headers. For each shard, read the first eight bytes as an unsigned little-endian header length, then read exactly that many JSON bytes. Exclude `__metadata__`, verify the keys against the shard index and map each tensor name to its shape array. The test's `shape_digest` hashes the UTF-8 encoding of `json.dumps(shapes, sort_keys=True, separators=(",", ":"))`. Dropping only `mtp.*` yields the second digest for the Transformers model. Neither digest depends on tensor values or dtypes.

Numerical parity covers tiny weights and identical CoAI-packed tensors. Pretrained predictions, MTP numerics, raw media preprocessing and accelerator kernels are outside these comparisons.

For separate CPU versus CUDA checks, use full FP32 on both sides. In a PyTorch 2.5.1 smoke test on an RTX 3060 Laptop GPU, disabling cuDNN TF32 reduced the maximum absolute logit difference from `7.26e-4` to `7.86e-7` with the tiny default model and eager attention. Matrix multiplication already used full FP32. The pytest suite leaves accelerator settings alone.
