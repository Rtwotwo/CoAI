"""Keep the self-contained animated wordmark and mapped source directories valid."""

from base64 import b64decode
from pathlib import Path
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[2]


def test_animated_logo_embeds_the_static_master():
    """A remote Markdown renderer may not resolve external SVG dependencies."""
    assets = ROOT / "docs" / "assets"
    svg = assets / "coai-wordmark.svg"
    image = ElementTree.parse(svg).find(".//{http://www.w3.org/2000/svg}image")
    source = image.attrib["{http://www.w3.org/1999/xlink}href"]
    header, payload = source.split(",", 1)
    assert header == "data:image/png;base64"
    assert b64decode(payload, validate=True) == (assets / "coai-wordmark.png").read_bytes()
    assert "prefers-reduced-motion: reduce" in svg.read_text(encoding="utf-8")
    assert 'src="docs/assets/coai-wordmark.svg"' in (ROOT / "README.md").read_text(encoding="utf-8")
