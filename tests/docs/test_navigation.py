"""Keep the homepage, example index and family documentation in sync."""

from pathlib import Path
import re

import coai


ROOT = Path(__file__).resolve().parents[2]


def test_model_index_and_homepage_cover_each_domain():
    home = (ROOT / "README.md").read_text(encoding="utf-8")
    index = (ROOT / "docs/modeling.md").read_text(encoding="utf-8")
    section = index.split("<!-- BEGIN MODEL INDEX -->")[1].split("<!-- END MODEL INDEX -->")[0]
    assert set(re.findall(r"\]\(src/coai/models/(\w+)\)", home)) == set(coai.list_domains())
    for entry in coai.list_architectures():
        path = entry.package.replace(".", "/")
        family = path.split("/")[-1]
        for role in ("modeling", "configuration"):
            assert section.count(f"](../src/{path}/{role}_{family}.py)") == 1
        assert f"`{entry.model_type}`" in section


def test_example_index_is_complete():
    examples = ROOT / "examples"
    rows = (examples / "README.md").read_text(encoding="utf-8")
    assert set(re.findall(r"\]\(([\w-]+\.py)\)", rows)) == {p.name for p in examples.glob("*.py")}


def test_navigation_targets_exist():
    for name in ("README.md", "docs/quickstart.zh-CN.md", "docs/modeling.md",
                 "docs/architecture.md", "examples/README.md"):
        page = ROOT / name
        text = page.read_text(encoding="utf-8")
        destinations = re.findall(r'\]\(([^)\s]+)\)|(?:href|src)="([^"]+)"', text)
        for markdown, html in destinations:
            link = markdown or html
            if link.startswith(("https://", "http://")):
                continue
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            assert target.exists(), (name, link)
            if anchor and target.suffix == ".md":
                source = target.read_text(encoding="utf-8")
                titles = re.findall(r"^#+ (.+)$", source, re.M)
                assert anchor in {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
                                  for title in titles}, (name, link)
