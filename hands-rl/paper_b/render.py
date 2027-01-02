"""Typeset the English source with ReportLab. No remote font dependencies."""

import re
from pathlib import Path
from xml.sax.saxutils import escape
from matplotlib import get_data_path
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor as col

base = Path(get_data_path()) / "fonts" / "ttf"
for face, name in [("S", "DejaVuSans"), ("B", "DejaVuSans-Bold"), ("T", "DejaVuSerif")]:
    pdfmetrics.registerFont(TTFont(face, str(base / (name + ".ttf"))))
W, H = A4
navy = "#152e43"
green = "#006c69"


def page(c, src, num, n, scale):
    m = 46
    width = W - 2 * m

    def rect(x, y, w, h, hex):
        c.setFillColor(col(hex))
        c.rect(x, y, w, h, fill=1, stroke=0)

    rect(m, H - 32, 24, 4, green)
    c.setFillColor(col(navy))
    c.setFont("B", 8)
    c.drawString(m + 33, H - 33, "POLICY OPTIMIZATION     /     STUDY B")
    c.drawRightString(W - m, H - 33, "CONTROLLED SIMULATION")
    rect(m, 40, width, 0.6, "#b7c9cf")
    c.setFillColor(col(navy))
    c.setFont("S", 8)
    c.drawString(
        m,
        24,
        "Aitachi Hand    /    Research manuscript    •    Actor updates and baseline choice",
    )
    c.drawRightString(W - m, 24, f"{num:02d}    /    {n:02d}")
    y = H - 56
    for b in src.strip().split("\n\n"):
        b = b.strip()
        if b.startswith("!["):
            caption, img = re.match(r"!\[(.+)\]\((.+)\)", b).groups()
            im = ImageReader(img)
            iw, ih = im.getSize()
            rw = width * scale
            rh = rw * ih / iw
            c.drawImage(im, (W - rw) / 2, y - rh, rw, rh)
            y -= rh + 4
            b = caption
        if b.startswith("|"):
            for j, l in enumerate(b.splitlines()):
                if j == 1:
                    continue
                cells = [k.strip() for k in l.strip("|").split("|")]
                rect(
                    m,
                    y - 18,
                    width,
                    18,
                    navy if j == 0 else ("#e8f4f3" if j % 2 == 0 else "#f2f6f9"),
                )
                c.setFillColor(col("#ffffff" if j == 0 else navy))
                c.setFont("B" if j == 0 else "S", 8)
                c.drawString(m + 5, y - 12, cells[0])
                for i, v in enumerate(cells[1:]):
                    c.drawRightString(
                        m
                        + width
                        - 6
                        - (len(cells) - 2 - i) * (108 if len(cells) == 4 else 92),
                        y - 12,
                        v,
                    )
                y -= 18
            y -= 8
            continue
        face, size, ink, gap = "T", 10, navy, 9
        eq = False
        if b.startswith("### "):
            face, size, ink, gap = "B", 11.5, green, 5
        elif b.startswith("## "):
            face, size, gap = "B", 16.4, 14
        elif b.startswith("# "):
            face, size, gap = "B", 22, 13
        elif b.startswith("> "):
            face, size, ink, eq = "S", 10, green, True
        elif b.startswith(("Figure", "Table", "Research manuscript", "[")):
            face, size, ink = "S", 8.5, "#325365"
        b = b.lstrip("#> ")
        size *= scale
        p = Paragraph(
            escape(b),
            ParagraphStyle(
                "p",
                fontName=face,
                fontSize=size,
                leading=size * 1.39,
                textColor=col(ink),
            ),
        )
        ph = p.wrap(width - (18 if eq else 0), H)[1]
        if eq:
            rect(m, y - ph - 10, width, ph + 10, "#e6f5f2")
            y -= 5
        p.drawOn(c, m + (9 if eq else 0), y - ph)
        y -= ph + gap * scale + (5 if eq else 0)
    return y


def main():
    blocks = Path("paper.md").read_text(encoding="utf8").split("\n---\n")
    c = canvas.Canvas("paper.pdf", pagesize=A4, invariant=1)
    c.setTitle("When a better value fit fails to improve the policy")
    c.setAuthor("Aitachi Hand | Study B")
    for i, txt in enumerate(blocks, 1):
        scale = 1.05
        while True:
            remaining = page(
                canvas.Canvas(None, pagesize=A4), txt, i, len(blocks), scale
            )
            if remaining > 51:
                break
            scale -= 0.015
            assert scale > 0.8
        print(i, round(scale, 3), round(page(c, txt, i, len(blocks), scale)))
        c.showPage()
    c.save()


if __name__ == "__main__":
    main()
