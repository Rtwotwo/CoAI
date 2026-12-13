"""Require discoverable primary references in every shipped model family."""

import ast
from pathlib import Path
import re
import tokenize
from io import StringIO

import coai


def test_family_sources_are_documented_in_code():
    models = Path(coai.__file__).resolve().parent / "models"
    files = [p for pattern in ("modeling_*.py", "configuration_*.py")
             for p in models.glob("*/" + pattern) if p.parent.name != "auto"]
    assert len(files) >= 2 * len(coai.list_architectures())
    missing = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        notes = [ast.get_docstring(ast.parse(text)) or ""]
        notes.extend(t.string for t in tokenize.generate_tokens(StringIO(text).readline)
                     if t.type == tokenize.COMMENT)
        if not re.search(r"https://[^/\s]+/\S+", "\n".join(notes)):
            missing.append(str(path.relative_to(models)))
    assert not missing, f"Add paper or upstream links to model source comments in {missing}"
