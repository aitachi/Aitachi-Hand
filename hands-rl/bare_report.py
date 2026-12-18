"""Build the two-page benchmark from the archived trials and PPO telemetry."""

import os

import numpy as np
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from bare import OUT, score
from bare_audit import NAMES, audit


def report():
    stats = audit()
    x = np.load(OUT / "ppo_11_new.npz")["x"]
    r = score(x)
    assert r["ok"]
    pdfmetrics.registerFont(
        TTFont("cn", os.getenv("REPORT_FONT", "C:/Windows/Fonts/simhei.ttf"))
    )
    c = Canvas(str(OUT / "report.pdf"), pagesize=(600, 820))
    c.setTitle("ORCA | 三指空中转盖与定位误差")
    c.setAuthor("Aitachi")
    ink = "#102d44"
    blue = "#145eaa"
    green = "#007467"

    def line(y, s, size=11, x0=38, col=ink):
        assert x0 + pdfmetrics.stringWidth(s, "cn", size) < 582, s
        c.setFillColor(col)
        c.setFont("cn", size)
        c.drawString(x0, 820 - y, s)

    def header(n, s):
        line(40, "AITACHI   /   ORCA V2    +    MUJOCO   3.17", 11, col=green)
        line(85, s, 23)
        line(
            795,
            f"IN-HAND ROTATION     /     SIMULATION ONLY                                     0{n}   /   02",
            10,
            col=green,
        )

    header(1, "原装三指怎样在空中转完一圈")
    line(119, "PPO   /   训练种子 11   /   新定位误差组首个初态 220000   /   2 ms 采样")
    line(
        164,
        f"{r['spin']:.2f}°        {sum(r['swaps'])} 次换位       {len(x) * 0.002:.2f} 秒",
        21,
        col=green,
    )
    line(194, "拇指、食指、中指直接接触瓶盖。手臂和腕固定，瓶盖为重力下的自由体。")
    line(215, "指尖闭合时下探 0.8 mm，抬起后两指持续承力，第三指卸力回摆，再轮换。")
    for top, title, v, maxv, col in [
        (260, "累计转角  /  °", x[:, 41] - x[299, 41], 380, blue),
        (431, "盖心相对初始标称高度  /  mm", (x[:, 18] - 0.18) * 1000, 8, green),
    ]:
        line(top, title, 13, col=col)
        for k in (0, 0.5, 1):
            y = top + 115 - k * 92
            c.setStrokeColor("#cfdee6")
            c.line(74, 820 - y, 554, 820 - y)
            line(y + 3, f"{maxv * k:g}", 9)
        path = c.beginPath()
        for i, val in enumerate(v):
            (path.lineTo if i else path.moveTo)(
                74 + 480 * i / (len(v) - 1), 820 - top - 115 + 92 * val / maxv
            )
        c.setStrokeColor(col)
        c.setLineWidth(1.4)
        c.drawPath(path)
        for t in (0, 2, 4, 6, 8):
            line(top + 133, f"{t} s", 9, 70 + 480 * t / 8.12)
    line(613, "逐步验收", 15, col=green)
    line(
        641,
        f"{r['launch'] * 0.002:.3f} s 首次离台，此后台面接触为零。0.60 s 起计角，最低相对高度 {r['low_mm']:.2f} mm。",
    )
    line(
        663,
        f"各指换位 20 次。旋转阶段任意 100 ms 至少前进 {r['progress']:.2f}°，峰值指力 {r['peak']:.2f} N。",
    )
    line(
        685,
        f"末 200 ms 最大角速率 {r['speed']:.4f} rad/s，最大线速率 {r['slip'] * 1000:.3f} mm/s。",
    )
    line(
        735,
        "滚动摩擦参数为 0.0045 m，尚未实测标定。恢复旧值后的失败见次页。",
        11,
        col="#a23f17",
    )
    c.showPage()
    header(2, "定位误差下的对照实验")
    line(119, "每格为严格通过数 / 总数。学习方法各用三个训练种子，重复评测同一批初态。")
    for i, (key, label) in enumerate(
        zip(
            [None, "main", "sensor", "new", "wide", "heavy", "roll"],
            ["测试组", "标准", "原误差", "新误差", "大偏移", "增重", "旧摩擦"],
        )
    ):
        y = 164 + i * 34
        if i % 2 == 0:
            c.setFillColor("#e5f3f3")
            c.rect(31, 812 - y, 538, 30, fill=1, stroke=0)
        line(y, label, 11)
        for j, (m, name) in enumerate(NAMES.items()):
            v = stats[m].get(key)
            line(
                y,
                name if not key else f"{v['passed']}/{v['n']}",
                11,
                134 + j * 90,
                green if key == "new" else ink,
            )
    line(413, "标准组每轴初始偏移 ±0.45 mm。原、新误差组另加每轴 ±0.18 mm 测量偏差。")
    line(435, "大偏移为 ±1.5 mm，增重为质量及惯量乘 1.4，这两组均无测量误差。")
    line(480, "固定轨迹已经能通过多数小误差试验", 15, col=green)
    line(
        511,
        "新测 96 个初态，固定轨迹通过 94 个，逆运动学通过 95 个。SAC 通过率 99.3%。",
    )
    line(533, "大偏移下固定轨迹只通过 5/32，逆运动学为 30/32，PPO 三次均为 32/32。")
    line(555, "原误差组去掉闭合下探，逆运动学从 47/48 降至 31/48。恢复大托台为 48/48。")
    line(601, "对滚动摩擦高度敏感", 15, col="#a23f17")
    line(
        633,
        "滑动摩擦固定为 1.2。滚动摩擦从 0.0045 m 调回 0.002 m，原误差组 528 次均失败。",
    )
    line(655, "旧指垫 PPO 为 105/144。接触参数和控制器均有变化，无法单独归因于训练。")
    line(700, "成功要求离台后不回落、三指交替且各换位至少 19 次、转角 360° 至 370°。")
    line(722, "末 200 ms 角速率低于 0.1 rad/s、线速率低于 3 mm/s。完整判据见 bare.py。")
    c.save()


if __name__ == "__main__":
    report()
