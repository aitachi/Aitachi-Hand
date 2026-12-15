"""Generate the high-friction report from the checked trial logs."""

from audit_grip import audit, D
import os
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

results = audit()
pdfmetrics.registerFont(
    TTFont("zh", os.getenv("REPORT_FONT", "C:/Windows/Fonts/simhei.ttf"))
)
c = Canvas(str(D / "report.pdf"), pagesize=(595, 842))
c.setTitle("Aitachi-Hand / 高摩擦掌心旋转")
c.setAuthor("Aitachi")
navy = "#122E46"
green = "#006F68"


def text(y, s, x=40, size=11, color=navy):
    assert x + pdfmetrics.stringWidth(s, "zh", size) < 565, s
    c.setFont("zh", size)
    c.setFillColor(HexColor(color))
    c.drawString(x, y, s)


def bar(y, x, w, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, 13, fill=1, stroke=0)


def heading(page, title):
    text(
        794,
        "AITACHI-HAND   /   MUJOCO 3.17.0                       2026.12.16    " + page,
        size=12,
        color=green,
    )
    text(748, title, size=23)


def section(y, s):
    text(y, s, size=15, color=green)


heading("01", "摩擦系数 1.20 下，能在 3 秒内转稳吗？")
text(
    713,
    "掌面与硬币的滑动摩擦系数均为 1.20，指尖为 1.25。每种方法使用相同的 100 个测试初态。",
)
section(665, "01   三秒内转满 360° 并停稳")
for j, a in enumerate(["cem", "ppo", "sac", "prior"]):
    r = results["strict"][a]["three"]
    y = 623 - j * 36
    text(y, "共享初始控制" if a == "prior" else a.upper())
    bar(y - 1, 137, 300, "#E2ECEE")
    bar(y - 1, 137, 300 * r["hits"] / r["n"], green if j == 0 else "#47739A")
    text(y, f"{r['hits']}/{r['n']}  {r['hits'] / r['n']:.1%}", x=451)
text(474, "共享初始控制仅测一次。其他各组有 3 个训练种子，每个种子复用同一批初态。")
section(430, "02   各种子结果及额外条件")
for x, t in zip(
    [40, 119, 270, 386, 484],
    ["算法", "种子 11 / 22 / 33", "全程有支撑", "6 秒达标", "成功中位"],
):
    text(397, t, x, 10, green)
for j, a in enumerate(["cem", "ppo", "sac"]):
    r = results["strict"][a]
    for x, t in zip(
        [40, 119, 270, 386, 484],
        [
            a.upper(),
            " / ".join(map(str, r["per_seed"])),
            str(r["three"]["no_air"]) + "/300",
            str(r["six"]["hits"]) + "/300",
            str(r["three"]["median_sec"]) + " s",
        ],
    ):
        text(365 - 29 * j, t, x)
text(263, "全程有支撑按每个 20 ms 采样帧均检测到掌面接触统计。6 秒为同次测试延长观察。")
text(
    242, "主判据沿用 V2，连续 3 帧无支撑即失败。若要求每帧都有支撑，PPO 在三组中领先。"
)
section(195, "03   如何解读")
text(
    162,
    "额外预算的反馈 CEM 在另一批 200 个初态中通过 117 次，其中 63 次每帧均有掌面接触。",
)
text(
    140, "它使用更多搜索预算且评测初态不同，不参与上方排名。多数成功回合靠近三秒上限。"
)
text(
    88,
    "数据与脚本   hands-rl/grip/metrics.json   ·   audit_grip.py   ·   grip_train.py",
    size=10,
    color=green,
)
c.showPage()
heading("02", "训练、复验与失败边界")
section(692, "01   共享控制器与奖励")
for j, s in enumerate(
    [
        "先用交叉熵法寻找双指扫动，再细化每帧指令。验证集选出 8 帧周期，所有算法共享。",
        "PPO 和 SAC 从观测计算六维调整量，CEM 搜索固定六维调整量。每种方法各训练 3 次，",
        "每次 4096 个周期决策。奖励采用带方向的净进度，扣除逆转、漂移、离掌、穿透与突变，",
        "成功停稳后按剩余时间加分。所有控制均通过关节伺服，未施加硬币外力或力矩。",
        "早期参数化扫动的三组算法 3 秒均为 0/300。6 秒内 PPO 272、SAC 258、CEM 269 次达标。",
    ]
):
    text(656 - 23 * j, s)
section(501, "02   物理验收")
for j, s in enumerate(
    [
        "按掌坐标系逐帧展开有符号转角。顺时针净旋转至少一圈，至少 5 帧接触指尖，末尾连续",
        "5 帧保持掌面支撑，角速度低于 0.5 rad/s，线速度低于 0.02 m/s。漂移超过 22 mm、",
        "穿透超过 2 mm、姿态失稳、非有限状态或单帧大跳变均判失败。采样周期为 20 ms。",
        "初始位置扰动标准差 1.2 mm。计时不含 0.2 秒静置，动力学步长 2 ms。",
    ]
):
    text(465 - j * 23, s)
section(330, "03   同一 CEM 策略的敏感性")
for j, s in enumerate(
    [
        "Linux 上使用种子 11 的策略重新运行，100 张初态的判定逐项一致。静置、随机动作、",
        "原版低摩擦控制器在高摩擦环境下均为 0/100。物理步长在静置后缩到 1 ms 为 35/100，",
        "初始扰动加倍为 20/100。Windows 重放同为 51/100，但仅 86 个初态与 Linux 逐项一致。",
        "控制结果对求解精度、平台和初态敏感。材料参数仍待测量，未进行实物机械手验证。",
    ]
):
    text(293 - j * 23, s)
text(
    97,
    "主评测种子 30000–30099   /   反馈试验 40000–40199   /   非实物测试",
    size=10,
    color=green,
)
c.save()
