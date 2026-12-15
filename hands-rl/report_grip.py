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


heading("01", "双指基线    /    摩擦系数 1.20")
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
heading("02", "双指基线    /    训练、复验与失败边界")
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
c.showPage()
heading("03", "四指协作    /    转满一圈并停稳")
import json

trials = json.loads((D / "four_eval.json").read_text())
short = [r for r in trials if r["success"] and r["steps"] <= 150]
demo = next(r for r in short if not r["air"])
text(
    706,
    "食指、中指、无名指和小指分别控制三个关节。拇指不参与。每八帧重复一次推进与释放。",
)
text(682, "直径 22 mm 的硬币保持自由关节。掌面和硬币摩擦系数 1.20，四个指尖为 1.25。")
section(629, "01   四指 CEM 控制器    /    100 个独立初态")
for j, (label, num) in enumerate(
    [
        ("3 秒内", len(short)),
        ("3 秒全程有支撑", sum(not r["air"] for r in short)),
        ("延长至 6 秒", sum(r["success"] for r in trials)),
    ]
):
    y = 586 - 34 * j
    text(y, label)
    bar(y, 174, 300, "#DCE8EE")
    bar(y, 174, num * 3, green)
    text(y, f"{num}/100", 490)
section(462, "02   动画回放    /    初态 41001，2.84 秒，364.70°")
text(
    426,
    "指尖                  接触帧数             有效推动帧数            参与周期数",
    color=green,
)
for j, label in enumerate(["食指", "中指", "无名指", "小指"]):
    y = 393 - 28 * j
    text(y, label)
    for x, key in zip([174, 308, 461], ["hit", "push", "cycles"]):
        text(y, str(demo[key][j]), x)
for j, line in enumerate(
    [
        "每 20 ms 采样一次。要求单点法向力至少 1 mN、该指顺时针力矩超过 1 微牛米，",
        "且该帧净顺转超过 0.0001 rad 才算有效推动。每指至少推动 5 帧、跨 3 个周期，",
        "正向力矩与顺转增量乘积之和超过 1 微焦耳。该估计只用于筛查，不等同于精确做功。",
        "沿用转满 360° 和连续 5 帧停稳等要求。四指可以交替推动，不要求同时接触。",
        "初始摆位相对掌心调整为 (1.11, -8.25) mm，种子为 41000–41099。前两页为旧双指试验。",
        "四指版仅训练 CEM，尚无四指 PPO 或 SAC 对照。结果仅限 MuJoCo 仿真。",
    ]
):
    text(254 - j * 25, line)
text(
    69,
    "记录    four_eval.json     /     four_trace.json     /     gifs/coin_four.gif",
    color=green,
)
from contact_pages import pages

pages(c, D, heading, section, text, bar, green)
c.save()
