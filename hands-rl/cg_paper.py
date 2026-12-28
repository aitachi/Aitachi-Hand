"""Build the figures and journal-style PDF from manuscript.md and archived data."""

import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from cg_stats import DIAM, read
from cg_stats import ROOT as D

ink = "#112d44"
green = "#007669"
blue = "#3265a4"
rust = "#b15025"
gray = "#536a79"


def figures():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": gray,
            "ytick.color": ink,
            "xtick.color": gray,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": False,
            "axes.spines.left": False,
        }
    )
    data = read("summary")["results"]

    def finish(fig, name):
        fig.savefig(D / (name + ".png"), dpi=185, facecolor="white")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.35))
    fig.subplots_adjust(left=0.275, right=0.98, top=0.85, bottom=0.20)
    ax.set_title(
        "Where the controller receives the true friction pair",
        loc="left",
        weight="bold",
        pad=12,
    )
    for i, (name, label) in enumerate(
        zip(
            ("clean", "sensor", "mount", "default"),
            (
                "Both stages",
                "Pose selection only",
                "Online control only",
                "Neither stage",
            ),
        )
    ):
        r = data["stress_" + name]
        v = r["passed"] / r["n"] * 100
        ax.barh(i, 100, height=0.61, color="#eaf0f4")
        ax.barh(i, v, height=0.61, color=[green, green, blue, blue][i])
        ax.text(
            v - 1.5,
            i,
            f"{v:.1f}%",
            color="white",
            va="center",
            ha="right",
            weight="bold",
        )
        ax.text(98, i, f"{r['passed']} / 1050", ha="right", va="center")
        ax.text(-2, i, label, va="center", ha="right")
    ax.set(
        xticks=range(0, 101, 20),
        yticks=[],
        xlim=(0, 100),
        ylim=(3.5, -0.5),
        xlabel="Strict success (%)",
    )
    ax.tick_params(length=0)
    finish(fig, "friction")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    fig.subplots_adjust(left=0.132, right=0.98, bottom=0.22, top=0.84, wspace=0.4)
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list(
        "transfer", ["#edf3f7", "#79c4b9", "#005955"]
    )
    order = np.argsort(DIAM)
    for ax, k, title in zip(
        axs,
        ["replay", "retrieve"],
        ["A   One pose per trained policy", "B   Condition-specific pose"],
    ):
        a = np.array(data["extra_confirm_" + k]["grid"])[order].T / 30 * 100
        ax.imshow(a, vmin=0, vmax=100, aspect="auto", cmap=cmap)
        ax.set(
            xticks=range(7),
            xticklabels=[str(i) + ("*" if i % 2 else "") for i in sorted(DIAM)],
            yticks=range(5),
            yticklabels=[
                "1.2 / 2.0",
                "1.2 / 1.5",
                "1.1 / 2.0",
                "1.0 / 2.0",
                "1.2 / 3.0",
            ],
            xlabel="Diameter (mm)    * held out",
        )
        ax.set_title(title, loc="left", pad=10, weight="bold")
        ax.tick_params(length=0)
        for (i, j), v in np.ndenumerate(a):
            ax.text(
                j,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                color="white" if v > 65 else ink,
            )
    axs[0].set_ylabel("Sliding / rolling (mm)")
    finish(fig, "transfer")
    fig, ax = plt.subplots(figsize=(9, 4.35))
    fig.subplots_adjust(left=0.34, right=0.95, top=0.94, bottom=0.17)
    ints = read("intervals")
    names = {
        "allocation": "Pose only vs online only",
        "repeat_route": "Conditioned vs global pose",
        "track": "Extra yaw feedback",
        "actor": "PPO vs same control law",
        "alternate": "Alternating vs sequential",
        "terminal": "Terminal penalty",
        "platform": "Windows vs Linux",
    }
    ax.axvline(0, color=gray, lw=1, ls="--")
    for i, (k, name) in enumerate(names.items()):
        mid, lo, hi = ints[k]
        col = green if i < 2 else blue
        ax.plot([lo, hi], [i, i], color=col, lw=3)
        ax.scatter([mid], [i], color=col, s=48)
        ax.text(hi + 0.9, i, f"{mid:+.1f}", va="center", color=col, weight="bold")
    ax.set(
        yticks=range(len(names)),
        yticklabels=list(names.values()),
        ylim=(6.6, -0.6),
        xlim=(-10, 47),
        xlabel="Paired difference in strict success (percentage points)",
    )
    ax.tick_params(length=0, pad=6)
    finish(fig, "effects")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.7))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.84, bottom=0.21, wspace=0.33)
    for ax, z in zip(axs, [-0.5, 1.0]):
        ax.set_title(f"Vertical offset {z:+.1f} mm", loc="left", weight="bold")
        for p in range(2, 26):
            from cg import POSES

            x, y, h = POSES[p]
            if h != z:
                continue
            rows = [r for r in read("mechanics") if r["p"] == p]
            count = sum(r["support"] for r in rows)
            ax.scatter(
                x,
                y,
                c=[cmap(count / 12)],
                s=920,
                edgecolor=green if count >= 6 else "#dae4ec",
            )
            ax.text(
                x,
                y,
                str(count),
                ha="center",
                va="center",
                weight="bold",
                color="white" if count > 7 else ink,
            )
        ax.set(
            yticks=[-3, -1, 1],
            xticks=[1.5, 2.5, 3.5, 4.5],
            xlim=(0.95, 5.05),
            ylim=(-4, 2),
            xlabel="X offset (mm)",
            ylabel="Y offset (mm)",
        )
        ax.tick_params(length=0)
    finish(fig, "screen")


def pdf():
    win = "C:/Windows/Fonts/"
    for name, base in [
        ("Book", "times.ttf"),
        ("Head", "arialbd.ttf"),
        ("Small", "arial.ttf"),
    ]:
        pdfmetrics.registerFont(TTFont(name, os.getenv("FONT_" + name, win + base)))
    c = Canvas(str(D / "paper.pdf"), pagesize=(595, 842), invariant=1)
    c.setTitle("Contact geometry and feedback in three-finger in-hand rotation")
    c.setAuthor("Aitachi")
    pages = (D / "manuscript.md").read_text(encoding="utf8").strip().split("\n---\n")

    def label(x, y, s, size=9, font="Small", col=gray):
        c.setFillColor(col)
        c.setFont(font, size)
        c.drawString(x, 842 - y, s)

    for i, page in enumerate(pages, 1):
        label(50, 36, "AITACHI   /   DEXTEROUS MANIPULATION", 9, "Head", green)
        label(408, 36, "RESEARCH DRAFT     •     v4.7", 9)
        y = 58
        c.setStrokeColor("#cedce1")
        c.line(50, 795, 545, 795)
        for block in page.strip().split("\n\n"):
            block = block.strip()
            if not block:
                continue
            if block.startswith("!["):
                from PIL import Image

                file = D / block.split("](")[1][:-1]
                with Image.open(file) as img:
                    h = 495 * img.height / img.width
                c.drawImage(str(file), 50, 842 - y - h, width=495, height=h)
                y += h + 4
                continue
            if block.startswith("|"):
                rows = [
                    [x.strip() for x in r.strip("|").split("|")]
                    for r in block.splitlines()
                    if "---" not in r
                ]
                widths = [
                    max(pdfmetrics.stringWidth(r[j], "Head", 9) for r in rows)
                    for j in range(len(rows[0]))
                ]
                gap = (495 - sum(widths)) / len(widths)
                assert gap > 5, rows[0]
                for k, row in enumerate(rows):
                    c.setFillColor(
                        ink if k == 0 else ("#eaf3f4" if k % 2 else "#f5f8fa")
                    )
                    c.rect(50, 842 - y - 20, 495, 19.5, fill=1, stroke=0)
                    x = 50 + gap / 2
                    for w, v in zip(widths, row):
                        label(
                            x,
                            y + 14,
                            v,
                            9,
                            "Head" if not k else "Small",
                            "white" if k == 0 else ink,
                        )
                        x += w + gap
                    y += 20
                y += 10
                continue
            font, sz, lead, col, pad = "Book", 11.9, 16.6, ink, 10
            if block.startswith("# "):
                font, sz, lead, col, pad = (
                    "Head",
                    23 if i == 1 else 18,
                    28 if i == 1 else 23,
                    ink,
                    14,
                )
                block = block[2:]
                c.bookmarkPage(str(i))
                c.addOutlineEntry(block, str(i))
            elif block.startswith("## "):
                font, sz, lead, col, pad = "Head", 12, 16, green, 5
                y += 4
                block = block[3:]
            elif block.startswith(("Figure", "Table", "Draft", "Data availability")):
                font, sz, lead, col, pad = "Small", 9.4, 13, gray, 11
            elif block.startswith("["):
                font, sz, lead, col, pad = "Book", 11.1, 15.5, ink, 11
            elif block.startswith("> "):
                font, sz, lead, col, pad = "Head", 10.2, 15, green, 10
                block = block[2:]
            block = block.replace("&", "&amp;").replace("<", "&lt;")
            block = re.sub(
                r"\[([^]]+)\]\((https?://[^)]+)\)",
                r'<a href="\2" color="#176692">\1</a>',
                block,
            )
            p = Paragraph(
                block,
                ParagraphStyle(
                    "body", fontName=font, fontSize=sz, leading=lead, textColor=col
                ),
            )
            _, h = p.wrap(495, 800)
            p.drawOn(c, 50, 842 - y - h)
            y += h + pad
        print(i, round(y))
        assert y < 790, i
        c.line(50, 48, 545, 48)
        label(
            50, 814, "ORCA v2     /     Simulation study     •     Not peer reviewed", 8
        )
        label(500, 814, f"{i:02}   /   {len(pages):02}", 9, "Head", green)
        c.showPage()
    c.save()


if __name__ == "__main__":
    figures()
    pdf()
