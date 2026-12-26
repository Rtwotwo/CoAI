# Dense Qwen3.5 image and video parity

[The optional test](../tests/reference/test_qwen3_5_vl_parity.py) initializes the [Transformers 5.5.4 model](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/models/qwen3_5/modeling_qwen3_5.py) on CPU, imports its nested config into CoAI and loads its state dict strictly. Both models use FP32 and eager attention. The fixture has 206,908 parameters, three Gated DeltaNet blocks, one full-attention block, two vision blocks and tied embeddings. It uses no checkpoint, tokenizer, remote code or MTP head.

## Run from PowerShell

Start in the repository root. Activate the CPU Python environment or replace the first line with the path to its Python executable. The project's `reference` extra stays on Transformers 4.57.3, where these tests skip. The commands below reuse the existing PyTorch, pytest and compatible dependencies, including tokenizers 0.22.2. Only the wheel installation needs network access on a cold cache.

```powershell
$py = (Get-Command python.exe).Source
$target = & $py -c "import tempfile; print(tempfile.mkdtemp(prefix='coai-q35-hf554-'))"
& $py -m pip install --target $target --only-binary=:all: --no-deps --no-compile `
    'transformers==5.5.4' 'huggingface-hub==1.33.0' 'safetensors==0.8.0' 'typer==0.30.1'
$target
```

For subsequent runs, reuse the printed directory as `$target`. The Python process prepends it to `sys.path` before imports. Hiding optional media packages in this process avoids an incompatible `torchvision::nms` registration and audio imports. The test passes packed tensors directly to the model.

```powershell
$env:PYTHONPATH=(Resolve-Path src).Path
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
raise SystemExit(pytest.main(["-q", "-p", "no:cacheprovider", "tests/reference/test_qwen3_5_vl_parity.py"]))
'@ | & $py - $target
```

## What is compared

- Each unpadded row contains 27 tokens, one rectangular image and a four-frame video with two timestamps. The rows use opposite media orders and different grid shapes, giving next positions 20 and 24. Transformers receives explicit `mm_token_type_ids`. CoAI also infers them during prefill.
- The tests compare merged image and video embeddings, all three rotary axes, decoder hidden states and logits. A shared random projection of the logits checks gradients for all 88 distinct parameter tensors and both packed pixel tensors. This runs on the full prompt and through one cached token. The latter uses CoAI's differentiable `inspect` and forward methods. `torch.autograd.graph.allow_mutation_on_saved_tensors()` preserves the tensors needed for backward when Transformers updates recurrent memory in place.
- Prefill and two single-token decode steps check logits, row selection with duplication, masks, rotary cursors, keys, values, recurrent memory and convolution history. [Transformers' cache](https://github.com/huggingface/transformers/blob/v5.5.4/src/transformers/cache_utils.py) stores four convolution samples. CoAI keeps the last three required by the next step. The unpadded HF decode uses cache length and `rope_deltas` to derive the next position.

This checks the model given identical CoAI-packed inputs. It does not test image resizing, tokenization, video sampling, pretrained weights or accelerator kernels.
