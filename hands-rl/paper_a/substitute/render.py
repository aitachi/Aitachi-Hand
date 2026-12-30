"""Render the page-separated standalone manuscript and its inline exhibits."""

import re
from pathlib import Path

from matplotlib import font_manager
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

D = Path(__file__).resolve().parent
for alias, family, weight in [
    ("Text", "DejaVu Serif", "normal"),
    ("Title", "DejaVu Sans", "bold"),
    ("UI", "DejaVu Sans", "normal"),
]:
    pdfmetrics.registerFont(
        TTFont(
            alias,
            font_manager.findfont(
                font_manager.FontProperties(family=family, weight=weight)
            ),
        )
    )
navy = "#102c43"
teal = "#006e69"
muted = "#485f70"
pages = (D / "paper.md").read_text(encoding="utf8").strip().split("\n---\n")
c = Canvas(str(D / "paper.pdf"), pagesize=(595, 842), invariant=1)
c.setTitle("Which part of an adaptive critic helps? | Paper A")


def text(x, y, s, font="UI", size=9, color=muted):
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    c.drawString(x, y, s)


for number, page in enumerate(pages, 1):
    text(46, 804, "AITACHI   /   CONTROL & LEARNING", "Title", 9, teal)
    text(407, 804, "PAPER A     /     RESEARCH DRAFT", size=8)
    c.setStrokeColor(HexColor(teal))
    c.line(46, 791, 549, 791)
    y = 778
    for block in page.strip().split("\n\n"):
        block = block.strip()
        if block.startswith("!["):
            path = D / block.split("](")[1][:-1]
            w, h = ImageReader(str(path)).getSize()
            height = h * 500 / w
            y -= height
            c.drawImage(ImageReader(str(path)), 46, y, 500, height)
            y -= 10
        elif block.startswith("|"):
            rows = [
                [s.strip() for s in row.strip("|").split("|")]
                for row in block.splitlines()
            ]
            widths = [
                max(pdfmetrics.stringWidth(s, "Title", 9) for s in col) + 12
                for col in zip(*rows, strict=True)
            ]
            assert sum(widths) < 504, (number, widths)
            for j, row in enumerate(rows):
                if j == 1:
                    continue
                y -= 21
                c.setFillColor(
                    HexColor(
                        navy if j == 0 else ("#e6f3f2" if j % 2 == 0 else "#f3f6f9")
                    )
                )
                c.rect(46, y, 503, 21, fill=1, stroke=0)
                x = 52
                for idx, s in enumerate(row):
                    text(
                        x,
                        y + 6,
                        s,
                        "Title" if not j else "UI",
                        9,
                        "#ffffff" if j == 0 else navy,
                    )
                    x += widths[idx] + (503 - sum(widths)) / len(widths)
            y -= 13
        else:
            style = ("Text", 11.2, 16.4, navy)
            if block.startswith("# "):
                style = ("Title", 18, 23, navy)
            if block.startswith("## "):
                style = ("Title", 12, 16, teal)
            if block.startswith("> "):
                style = ("UI", 10, 14, teal)
            if block.startswith("Figure"):
                style = ("UI", 9, 13, muted)
            font, size, leading, color = style
            body = (
                block.lstrip("#> ")
                .replace("\n> ", "    ")
                .replace("&", "&amp;")
                .replace("<", "&lt;")
            )
            body = re.sub(
                r"\[([^\]]+)\]\((https?://[^)]+)\)",
                r'<a href="\2" color="#006e69">\1</a>',
                body,
            )
            p = Paragraph(
                body,
                ParagraphStyle(
                    "body",
                    fontName=font,
                    fontSize=size,
                    leading=leading,
                    textColor=color,
                ),
            )
            _, h = p.wrap(503, 800)
            y -= h
            p.drawOn(c, 46, y)
            y -= 10
    print(number, round(y))
    assert y > 48
    c.line(46, 47, 549, 47)
    text(
        46,
        29,
        "SIMULATION STUDY     /     INTERNAL PROTOCOL  63c23fe     /     NOT PEER REVIEWED",
        size=8,
    )
    text(502, 29, f"{number:02} / {len(pages):02}", "Title", 9, teal)
    c.showPage()
c.save()
