# Contributing to CoAI

**Co-create AI. Connect Tasks.** You can help someone understand a model,
improve an existing component or connect two tasks in a runnable example.
When combining tasks, show what passes between them and how to check
the result of each step. A small example makes it easier for the next
contributor to replace a component or reproduce a failure.

Start with a small experiment you can repeat. A result from a CPU-only
machine can be just as useful as a new CUDA measurement.

## Reproduce the hybrid cache experiment

[Open the notebook](../notebooks/hybrid_cache_replay.ipynb) or use
[Colab](https://colab.research.google.com/github/Rtwotwo/CoAI/blob/main/notebooks/hybrid_cache_replay.ipynb).
The default experiment needs no model download. From a checkout, run

```sh
python -m pip install -e .
python examples/hybrid_multimodal.py
python tools/benchmark_recurrent_batch.py --device cpu
```

Try a [changed-image control](../notebooks/README.md#can-a-cache-miss-change-the-next-token)
with `python notebooks/hybrid_precision.py`. Record the two leading token
IDs and the difference between their scores. Repeat with `--backend sdpa`
to see whether the same case depends on the attention implementation.

Pick one question and change one variable.

- Does changing a single image invalidate every following text block?
- If two video branches pause at different times, does a fresh forward
  produce the same logits and recurrent state?
- How does the number of distinct sequence lengths change the memory
  and latency of grouped execution on your hardware?

Use the [reproduction form](https://github.com/Rtwotwo/CoAI/issues/new?template=reproduction.yml)
for an unexpected difference or an independently measured comparison.
Include a minimal synthetic input, revision and device. Avoid personal data
and model weights. Report slowdowns and errors alongside improvements.

## Submit a change

Add a focused regression in the matching test directory. For a numerical
change, compare outputs and gradients against an independent baseline.
Preserve model keys and old checkpoints where possible. Document explicit
migration options if a training state needs different parameter groups.

Keep code comments and docstrings in English. Link to the public paper,
checkpoint configuration or upstream source for the behavior under test.
Keep published measurements separate from estimates and record dtype,
shapes, hardware, warmups and sample counts.

For model changes, see the [development guide](../docs/development.md).
Regenerate dependent models with `python tools/expand_models.py` and
refresh the model index with `python tools/update_model_index.py` if needed.
Run the affected tests with `python -m pytest -q` and name anything you
could not run in the pull request.
