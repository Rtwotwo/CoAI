"""Load historical operator and harness paths under their canonical identities.

Only moved CoAI names are intercepted. A module imported under a former name
must share class objects, backend caches and registries with the new path.
The loader never executes a source file twice during normal imports.
"""

from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys

from .layout import HARNESS_GROUPS, OP_GROUPS


_RENAMES = {
    **{f"coai.harness.{name}": f"coai.harness.{group}.{name}"
       for group, names in HARNESS_GROUPS.items() for name in names},
    **{f"coai.kernels.{name}": f"coai.ops.{group}.{name}"
       for group, names in OP_GROUPS.items() for name in names},
    # Python resolves "from coai.kernels import paged_scatter" using the
    # canonical parent's __name__ after resolving the old root package.
    **{f"coai.ops.{name}": f"coai.ops.{group}.{name}"
       for group, names in OP_GROUPS.items() for name in names},
    "coai.kernels": "coai.ops",
}
_TREES = {
    "coai.kernels.cuda": "coai.ops.cuda",
    "coai.nn.attention": "coai.nn.attn",
    "coai.attn": "coai.nn.attn",
}


class _RelocatedModule(Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        # A disposable module keeps the canonical __spec__ untouched.
        return None

    def exec_module(self, module):
        sys.modules[module.__name__] = import_module(self.target)

    def get_code(self, fullname):
        """Allow historical python -m commands to use the canonical source."""
        # Running the target's code object in the old namespace gives
        # relative imports the wrong parent (e.g. harness instead of
        # harness.vlm). Use the canonical spec, package and argv[0] for
        # the duration of the command, then restore the caller's globals.
        launcher = (
            "from runpy import run_module as _run_module\n"
            f"_run_module({self.target!r}, run_name=__name__, alter_sys=True)\n"
        )
        return compile(launcher, f"<{fullname}>", "exec", dont_inherit=True)


class _CoAIMoves(MetaPathFinder):
    """Resolve explicit CoAI moves before the filesystem searches old paths."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("coai."):
            return None
        name = _RENAMES.get(fullname)
        if name is None:
            for source, dest in _TREES.items():
                if fullname == source or fullname.startswith(source + "."):
                    name = dest + fullname[len(source):]
                    break
        if name is None:
            return None
        original = find_spec(name)
        if original is None:
            return None
        return spec_from_loader(
            fullname, _RelocatedModule(name), origin=original.origin,
            is_package=original.submodule_search_locations is not None,
        )


def install_moves():
    """Install once after the canonical package has finished initialization."""
    if not any(isinstance(finder, _CoAIMoves) for finder in sys.meta_path):
        sys.meta_path.insert(0, _CoAIMoves())
