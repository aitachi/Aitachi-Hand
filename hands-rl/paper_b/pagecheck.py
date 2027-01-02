"""Check the offline report and the typeset article."""

from pathlib import Path
import re
import pymupdf
from playwright.sync_api import sync_playwright

with pymupdf.open("paper.pdf") as d:
    assert len(d) == 19
    full = " ".join(p.get_text() for p in d)
    assert all(
        k in full
        for k in [
            "11,248",
            "92.68%",
            "803",
            "6,336",
            "−0.003434",
            "3,276,800",
            "2 ε + L r²",
        ]
    )
    assert "\ufffd" not in full
    for p in d:
        for x, y, r, b, *_ in p.get_text("blocks"):
            assert min(x, y) > 0 and r < p.rect.width and b < p.rect.height
for f in ["UPDATE.md", "README.md", "paper.md", "../paper_a/decision/synthesis/AC.md"]:
    path = Path(f)
    for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf8")):
        if not link.startswith("http"):
            assert (path.parent / link).is_file(), link
with sync_playwright() as pw:
    b = pw.chromium.launch(channel="msedge", headless=True)
    p = b.new_page()
    p.goto(Path("report.html").resolve().as_uri())
    for link in p.locator("a").all():
        s = link.get_attribute("href")
        if s.startswith("#"):
            assert p.locator(s).count() == 1
        elif not s.startswith("http"):
            assert Path(s).is_file(), s
    assert p.locator("img").count() == 7
    assert p.evaluate("Array.from(document.images).every(x=>x.naturalWidth>0)")
    for width in [390, 1280]:
        p.set_viewport_size({"width": width, "height": 870})
        p.evaluate('document.querySelectorAll("details").forEach(d=>d.open=true)')
        print(
            width,
            p.evaluate("document.documentElement.scrollWidth"),
            p.locator("tr").count(),
        )
        assert p.evaluate("document.documentElement.scrollWidth") <= width
    b.close()
print("Local links, images, responsive widths and PDF passed")
