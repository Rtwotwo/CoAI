# Build and check a CoAI release

The distribution name is `coai-core`, the module is `coai` and the installed
console commands are `coai-bench`, `coai-eval` and `coai-models`. The checkout and wheel work
without a package-index release. The project currently requires Python
3.10+ and PyTorch 2.2+. Use a Python version supported by the selected
PyTorch wheel.

## Reproduce the checks

Run these commands from a clean checkout in a virtual environment with the
intended PyTorch build. Select the archives for the exact version being
checked. Keep old files in `dist/` out of release commands.

```sh
python -m pip install -e ".[test,release]"
python tools/expand_models.py --check
python tools/update_model_index.py --check
python -m pytest -q
python -m build
python -m twine check --strict dist/coai_core-0.16.0.tar.gz dist/coai_core-0.16.0-py3-none-any.whl
python tools/check_release.py dist/coai_core-0.16.0-py3-none-any.whl dist/coai_core-0.16.0.tar.gz
```

The default build creates a source distribution first and builds the wheel
from that archive. The [local verification script](../tools/check_release.py)
compares Python and CUDA sources, installs the wheel into a temporary
directory without fetching dependencies, checks module origins, executes
backpropagation and a checkpoint round trip, then loads the installed CLI
entry point. It reuses the interpreter's existing PyTorch installation.
A release test matrix should separately cover dependency resolution, the
minimum supported versions and each supported device.

For local use with standard dependency resolution, install one wheel.

```sh
python -m pip install dist/coai_core-0.16.0-py3-none-any.whl
python -m coai.harness
```

For the separate upstream compatibility suite, install the reference extra
in a clean environment and check that all reference cases run.

```sh
python -m pip install -e ".[reference]"
python -m pytest -q -s tests/reference
python examples/checkpoint_families.py
```

## Before publishing

Review metadata and the standalone [package description](package.md).
Confirm the intended PyPI project name and ownership with the publisher.
A missing public listing does not reserve a project name. Verify the tagged
commit, archive digests and supported runtime matrix. Prefer a restricted
release job using [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/).
This repository's verification script only operates on local files.

See the [Python Packaging User Guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/)
for the source archive and wheel workflow.
