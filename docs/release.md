# Build and check a CoAI release

The distribution name is `coai-core`, the module is `coai` and the installed
console commands are `coai-attention`, `coai-bench`, `coai-eval`, `coai-models`
and `coai-train`. The checkout and wheel work
without a package-index release. The project currently requires Python
3.10+ and PyTorch 2.2+. Use a Python version supported by the selected
PyTorch wheel.

## Reproduce the checks

The repository workflow in `.github/workflows/wheel.yml` checks the installed
package on Windows and Linux. It grants read access to repository contents
and has no publication job. Run the steps below locally before distributing
an archive. Keep device-specific benchmarks separate from CPU CI.

The CPU matrix uses PyTorch 2.8.0 on Linux and 2.11.0 on Windows. On
Windows the 2.8.0 CPU wheel reports Gloo as available but fails to create
the transport when ranks join a group. See the [upstream Gloo fix](https://github.com/pytorch/pytorch/pull/170491).
Keep the two-rank training checks enabled on both platforms.

Run these commands from a clean checkout in a virtual environment with the
intended PyTorch build. Select the archives for the exact version being
checked. Keep old files in `dist/` out of release commands.

```sh
python -m pip install -e ".[test,release,vision,weights]"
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

Use a separate environment to check the wheel with standard dependency
resolution. After installation, run the commands from a folder outside
the checkout to avoid importing a local copy.

```sh
python -m pip install dist/coai_core-0.16.0-py3-none-any.whl
python -m pip check
coai-train verify-llama4
coai-bench split-decode --device cpu --lengths 17 513 --repeats 1
coai-bench long-context --family llama4_text --chunk-size 8 --lengths 7 8 9
```

For the separate upstream compatibility suite, install the reference extra
in a clean environment. Review skipped tests against the intended version
and accelerator matrix. Some model families require a different upstream
release, as documented in their individual guides.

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
