"""Audit the bundled CUDA compilation units even on CPU-only test hosts."""

from pathlib import Path

from coai.kernels.cuda import runtime


def test_all_shipped_kernels_have_one_compilation_path():
    root = Path(runtime.__file__).parent
    # The C++ extension is built separately in coai.kernels.normalization.
    extension = ("binding.cu", "residual_rmsnorm.cu")
    generic = runtime._source_files("86")
    special = runtime._source_files("120a")
    assert sorted(generic + special + extension) == sorted(p.name for p in root.glob("*.cu"))
    assert generic[0] == "primitives.cu"
    assert "paged_step.cu" in generic and "paged_scatter.cu" in generic
    assert "paged_extend.cu" in generic
    assert special == ("mxfp4_sm120.cu",)
    for name in generic + special + extension:
        assert (root / name).read_text(encoding="utf-8").strip()
