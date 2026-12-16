"""Refresh the model table from this checkout's registry and package summaries.

Run python tools/update_model_index.py after adding a model. Use --check in
release jobs. No checkpoint is loaded and no model instance is constructed.
"""

import argparse
from importlib import import_module
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "modeling.md"
START = "<!-- BEGIN MODEL INDEX -->"
END = "<!-- END MODEL INDEX -->"


def summary(package):
    """Read the display name and one-paragraph overview from a package."""
    doc = import_module(package).__doc__ or ""
    name, _, overview = doc.strip().partition("\n\n")
    overview = " ".join(overview.split("\n\n")[0].split())
    if not name or not overview or "|" in name + overview or "\n" in name:
        raise ValueError(f"Expected a title and summary in {package}.__init__")
    return name, overview


def render():
    """Keep source links, model type identifiers and domain grouping together."""
    sys.path.insert(0, str(ROOT / "src"))
    try:
        from coai import list_architectures
    finally:
        sys.path.pop(0)
    domains = {}
    for row in list_architectures():
        if not row.package:
            continue
        domains.setdefault(row.domain, []).append(row)
    lines = [START, ""]
    for domain, entries in sorted(domains.items()):
        title, description = summary(f"coai.models.{domain}")
        lines.extend([
            f"### {title}", "",
            f"{description} Filter with `coai-models --domain {domain}`.", "",
            "| Implementation | Model type | Configuration | Core methods |",
            "| --- | --- | --- |",
        ])
        for entry in sorted(entries, key=lambda row: row.package):
            family = entry.package.rsplit(".", 1)[1]
            name, focus = summary(entry.package)
            path = f"../src/coai/models/{domain}/{family}"
            model = f"{path}/modeling_{family}.py"
            config = f"{path}/configuration_{family}.py"
            for link in (model, config):
                if not (GUIDE.parent / link).is_file():
                    raise FileNotFoundError(link)
            lines.append(
                f"| [{name}]({model}) | `{entry.model_type}` | [`{entry.config}`]({config}) | {focus} |"
            )
        lines.append("")
    return "\n".join([*lines, END])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the committed table is out of date")
    args = parser.parse_args()
    before = GUIDE.read_text(encoding="utf-8")
    if before.count(START) != 1 or before.count(END) != 1 or before.index(START) > before.index(END):
        raise ValueError("Missing or ambiguous model index markers")
    updated = before.split(START)[0] + render() + before.split(END)[1]
    if updated == before:
        print("Model index is current")
    elif args.check:
        raise SystemExit("Run python tools/update_model_index.py to refresh docs/modeling.md")
    else:
        GUIDE.write_text(updated, encoding="utf-8", newline="\n")
        print("Updated docs/modeling.md")


if __name__ == "__main__":
    main()
