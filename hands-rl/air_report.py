"""Rebuild the Chinese report after auditing the archived trial records."""

import os

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from air_audit import METHODS, audit
from air_turn import OUT, score

data = audit()
pdfmetrics.registerFont(
    TTFont("cn", os.environ.get("REPORT_FONT", "C:/Windows/Fonts/simhei.ttf"))
)
c = Canvas(str(OUT / "report.pdf"), pagesize=(595, 842))
c.setTitle("ORCA | 固定手腕三指空中捻转")
c.setAuthor("Aitachi")
navy = "#10293E"
blue = "#186BA8"
teal = "#00796B"
pale = "#EAF4F5"


def text(x, y, s, size=11, color=navy):
    assert x + pdfmetrics.stringWidth(s, "cn", size) < 578, s
    c.setFillColor(HexColor(color))
    c.setFont("cn", size)
    c.drawString(x, y, s)


def lines(y, *items):
    for i, s in enumerate(items):
        text(35, y - 19 * i, s)


def head(n, title):
    text(35, 799, "AITACHI    /    ORCA   V2      +      MUJOCO     3.17.0", 10, teal)
    text(479, 799, f"0{n}   /   02", 10, teal)
    text(35, 751, title, 22)
    text(
        35,
        34,
        "Aitachi-Hand     /     hands-rl/air     /     simulation only",
        10,
        teal,
    )


head(1, "固定手腕，三指在空中连续捻转瓶盖")
lines(
    709,
    "主回放选用 PPO 训练种子 11 的首个留出初态 170000。成功标准从首次离台开始执行。",
    "每 2 ms 核对接触和位姿。整个回合持续 6.68 秒，换位时另外两根手指继续承力。",
)
x = np.load(OUT / "ppo_11.npz")["x"]
r = score(x)
assert r["ok"]
t = np.arange(1, len(x) + 1) * 0.002


def curve(y, title, v, top, unit, color):
    text(35, y, title, 13, teal)
    c.setFillColor(HexColor(pale))
    c.rect(82, y - 106, 462, 84, fill=1, stroke=0)
    text(34, y - 28, str(top) + unit, 10)
    text(56, y - 106, "0", 10)
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(1.5)
    p = c.beginPath()
    for i in range(0, len(v), 3):
        (p.lineTo if i else p.moveTo)(
            82 + t[i] * 462 / 6.68, y - 106 + 84 * max(0, v[i]) / top
        )
    c.drawPath(p)
    for k in [0, 2, 4, 6]:
        text(80 + k * 462 / 6.68, y - 121, str(k) + "s", 9)


curve(
    652,
    "01    提起后持续悬空    /    盖心相对台面静置时的高度",
    (x[:, 18] - 0.18) * 1000,
    8,
    "mm",
    teal,
)
curve(
    501,
    "02    瓶盖偏航角    /    从 0.60 秒起计入任务角度",
    np.where(t >= 0.6, x[:, 41] - x[299, 41], 0),
    380,
    "°",
    blue,
)
lines(
    344,
    f"首次离台约 {r['launch'] * 0.002:.3f} 秒，此后台面接触为零。旋转及保持时盖心至少升高 {r['low_mm']:.2f} mm。",
    f"第 6.282 秒满一圈，最终 {r['spin']:.2f}°。最大局部回退 {r['back']:.3f}°，旋转期每 100 ms 均有净进展。",
    f"最后 200 ms 内角速度峰值 {r['speed']:.4f} rad/s，线速度峰值 {1000 * r['slip']:.3f} mm/s。",
)
text(35, 258, "03    换位与制动", 14, teal)
lines(
    228,
    "拇指、食指和中指分别完成 15、16、16 次有效换位。每次松指至少 20 ms，指垫反向移动",
    "超过 0.10 rad，另外两指法向力均高于 0.001 N。任意相邻三次换位覆盖全部三指。",
    "合格回合要求每指至少 15 次换位，正功超过 0.05 mJ，最大指力低于 6 N。末段角速度须",
    "低于 0.1 rad/s，线速度低于 3 mm/s，净角度为 360° 至 370°，全程最大回退小于 1°。",
)
text(
    35,
    97,
    "数据    ppo_11.npz    /    3,340 帧    /    25 帧每秒的动画仅供观察",
    10,
    teal,
)
c.showPage()
head(2, "同一套指尖动作下的控制策略对照")
lines(
    708,
    "标准组随机化初始朝向与平面位置。每种学习方法用 3 个训练种子，复用相同的留出初态。",
    "各列给出成功回合数和总数。同一初态的重复评测不能视作独立样本。",
)
for i, row in enumerate(
    [["策略", "标准", "大偏移", "定位误差", "加重"]]
    + [
        [label] + [str(v["success"]) + "/" + str(v["n"]) for v in data[k].values()]
        for k, label in METHODS.items()
    ]
):
    if not i % 2:
        c.setFillColor(HexColor(pale))
        c.rect(29, 635 - 30 * i, 535, 29, fill=1, stroke=0)
    for u, s in zip([36, 168, 269, 373, 473], row):
        text(u, 644 - 30 * i, s, 11, teal if not i else navy)
text(35, 440, "01    四种测试条件", 14, teal)
lines(
    410,
    "标准组各轴偏移 ±0.45 mm，共 100 个初态。大偏移组扩大到 ±1.50 mm，共 32 个初态。",
    "另取 48 个相同的初态，分别叠加各轴 ±0.18 mm 定位误差，或将质量从 2.5 g 增至 3.5 g。",
    "各组滑动摩擦系数均为 1.20。四组分别评测，未组合多种误差。",
)
text(35, 329, "02    如何解释结果", 14, teal)
lines(
    299,
    "所有组共享逆运动学、初始对位、分指夹紧和制动。每转动一个动作周期，策略调节指垫高度",
    "补偿、两指夹紧力与转动行程。PPO、SAC 各训练 2,048 个动作决策，CEM 搜索 8 代，每代",
    "16 组。SAC × 0.35 为观察首轮失稳后追加的限幅重训，单列结果。",
    "固定轨迹本身在标准组已全部通过。结果不足以证明学习策略提升了标准组的成功率。",
)
text(35, 187, "03    适用范围", 14, teal)
lines(
    157,
    "使用固定的 ORCA 手掌和三个被动圆形指垫，瓶盖由自由圆柱近似。保留重力，瓶盖无电机、",
    "无约束连接。指垫滚动摩擦参数为 0.002 m，已改变原指尖接触条件。未在裸指或实机复现。",
    "本任务只验证绕瓶盖自身近竖直轴的捻转，未评测翻面、开瓶螺纹或连续多圈。",
)
c.save()
