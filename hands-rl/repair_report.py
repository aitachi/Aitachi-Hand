"""Generate the six-page Chinese localization report and README comparison plots."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from bare_audit import audit

root = Path(__file__).resolve().parent
out = root / "bare_turn"
navy = "#142f47"
teal = "#00796e"
orange = "#b54b1e"
blue = "#2766b0"
gray = "#506577"


def read(path):
    return json.loads(path.read_text())


def group(folder):
    rows = []
    for seed in (11, 22, 33):
        data = read(root / folder / f"ppo_{seed}_sensor.json")
        assert [r["sample"] for r in data] == list(range(190000, 190048))
        rows += data
    return rows


def passed(rows):
    return sum(r["ok"] for r in rows)


def brake(file):
    rows = read(out / file)["trials"]
    assert [r["sample"] for r in rows] == list(range(190000, 190048))
    a, b = ([r[k] for r in rows] for k in ("step", "ramp"))
    return [
        passed(a),
        passed(b),
        *[np.median([r["first64_peak"] for r in t]) for t in (a, b)],
        sum(y["first64_peak"] < x["first64_peak"] for x, y in zip(a, b)),
    ]


def save(fig, name):
    fig.savefig(
        out / name, dpi=180, facecolor="white", metadata={"Software": "Aitachi"}
    )
    plt.close(fig)


def plots(old, new, flat, base):
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": navy,
            "axes.labelcolor": gray,
            "xtick.color": gray,
            "ytick.color": gray,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.5))
    fig.subplots_adjust(left=0.045, right=0.975, top=0.72, bottom=0.19, wspace=0.2)
    for ax, rows, title, labels, note in zip(
        axs,
        [(old, new), (flat, base)],
        ["PPO  /  Full system change", "IK  /  Closure depth only"],
        [("Pads", "Stock tips"), ("0 mm", "0.8 mm")],
        ["48 states x 3 training seeds", "48 states, no learned policy"],
    ):
        ax.text(0, 1.28, title, transform=ax.transAxes, weight="bold", size=14)
        ax.text(0, 1.1, note, transform=ax.transAxes, color=gray)
        for i, t in enumerate(rows):
            value = 100 * passed(t) / len(t)
            ax.barh(i, 100, color="#eaf0f4", height=0.55)
            ax.barh(i, value, color=[blue, teal][i], height=0.55)
            ax.text(3, i, labels[i], va="center", color="white", weight="bold")
            ax.text(
                104,
                i,
                f"{passed(t)}/{len(t)}   {value:.1f}%",
                va="center",
                ha="left",
                size=10,
                weight="bold",
            )
        ax.set(
            yticks=[],
            xticks=[0, 25, 50, 75, 100],
            xlim=(0, 146),
            ylim=(1.55, -0.55),
            xlabel="Strict pass rate (%)",
        )
    save(fig, "repair_rates.png")
    fig, ax = plt.subplots(figsize=(11, 3.5))
    fig.subplots_adjust(left=0.18, right=0.97, top=0.71, bottom=0.23)
    ax.text(
        0,
        1.29,
        "PPO  /  Same 48 noisy states, matched by training seed",
        transform=ax.transAxes,
        size=14,
        weight="bold",
    )
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    colors = ["#e4edf3", teal, orange, "#343856"]
    v = np.array([2 * (not b["ok"]) + (not a["ok"]) for a, b in zip(old, new)]).reshape(
        3, 48
    )
    assert np.bincount(v.ravel()).tolist() == [101, 38, 4, 1]
    ax.imshow(v, cmap=ListedColormap(colors), interpolation="nearest", aspect="auto")
    ax.set(
        yticks=range(3),
        yticklabels=["Seed 11", "Seed 22", "Seed 33"],
        xticks=[0, 8, 16, 24, 32, 40, 47],
        xlabel="Initial state ID minus 190000",
    )
    ax.set_xticks(np.arange(48) - 0.5, minor=True)
    ax.set_yticks(np.arange(3) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.3)
    ax.tick_params(which="both", length=0, pad=8)
    ax.legend(
        handles=[
            Patch(color=c, label=l)
            for c, l in zip(
                colors,
                ["Pass both  101", "Recovered  38", "Regressed  4", "Fail both  1"],
            )
        ],
        loc="lower left",
        bbox_to_anchor=(-0.012, 1),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    save(fig, "repair_pairs.png")
    x = np.load(out / "ppo_11_sensor.npz")["x"]
    fig, ax = plt.subplots(figsize=(11, 3.5))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.74, bottom=0.21)
    for j, (c, label) in enumerate(
        zip([teal, blue, "#883fab"], ["Thumb", "Index", "Middle"])
    ):
        ax.plot(np.arange(180) * 2, x[1200:1380, 29 + j], lw=2, label=label, color=c)
    ax.set(
        xlabel="Time in cycle 6 (ms)",
        ylabel="Normal force (N)",
        xlim=(0, 360),
        xticks=np.arange(0, 361, 60),
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.02), frameon=False)
    ax.text(
        0,
        1.09,
        "PPO 11  /  Sample 190000",
        transform=ax.transAxes,
        weight="bold",
        size=14,
    )
    save(fig, "repair_force.png")


def report():
    stats = audit()
    old, new = group("air"), group("bare_turn")
    flat, base = [read(out / f"{name}_sensor.json") for name in ("flat", "base_11")]
    assert [passed(t) for t in (old, new, flat, base)] == [105, 139, 31, 47]
    assert all(r["clear"] == r["ok"] for r in old)
    assert all(
        r["clear"] and (r["ok"] == (r["speed"] < 0.1 and r["slip"] < 0.003))
        for r in new
    )
    assert all(
        t["ramp"]["spin"] == b["spin"] and t["sample"] == b["sample"]
        for t, b in zip(read(out / "brake_pairs.json")["trials"], base)
    )
    assert stats["ppo"]["new"]["passed"] == 283
    plots(old, new, flat, base)
    pdfmetrics.registerFont(
        TTFont("cn", os.getenv("REPORT_FONT", "C:/Windows/Fonts/simhei.ttf"))
    )
    c = Canvas(str(out / "localization_repair.pdf"), pagesize=(600, 820), invariant=1)
    c.setTitle("ORCA 三指转盖 | 定位误差修复与对照实验")
    c.setAuthor("Aitachi")

    def line(y, s, size=11, x=36, col=navy, font="cn"):
        assert x + pdfmetrics.stringWidth(s, font, size) <= 574, s
        c.setFillColor(col)
        c.setFont(font, size)
        c.drawString(x, 820 - y, s)

    def block(y, title, *lines):
        line(y, title, 15, col=teal)
        for i, s in enumerate(lines):
            line(y + 26 + 19 * i, s)

    def page(i, title, sub):
        if i > 1:
            c.showPage()
        k = f"p{i}"
        c.bookmarkPage(k)
        c.addOutlineEntry(title, k)
        line(
            37,
            "AITACHI     /     ORCA V2      +      MUJOCO",
            10,
            col=teal,
            font="Helvetica-Bold",
        )
        line(37, "REPAIR STUDY    /    0" + str(i), 10, 447, gray, "Helvetica-Bold")
        line(82, title, 23)
        line(110, sub, 11, col=gray)
        c.setStrokeColor("#b9cdd3")
        c.line(36, 54, 564, 54)
        line(
            790,
            "Aitachi-Hand     /     hands-rl     /     bare_turn                                      "
            + str(i)
            + "  /  6",
            10,
            col=gray,
        )

    def chart(y, name):
        c.drawImage(str(out / f"repair_{name}.png"), 36, 820 - y - 168, 528, 168)

    def table(y, cols, rows):
        for i, row in enumerate(rows):
            c.setFillColor(navy if not i else ("#eaf3f4" if i % 2 else "#f6f8fa"))
            c.rect(36, 820 - y - i * 28 - 27, 528, 27, fill=1, stroke=0)
            for j, (x, v) in enumerate(zip(cols, row)):
                assert (
                    x + pdfmetrics.stringWidth(v, "cn", 10.5) < (cols + [565])[j + 1]
                ), v
                line(y + 18 + 28 * i, v, 10.5, x, "white" if not i else navy)

    page(
        1,
        "三指空中转盖的定位误差修复",
        "固定腕臂  /  原装 ORCA 末节网格  /  训练版本 9272825  /  仿真结果",
    )
    line(163, "72.9%   →   96.5%", 26, col=teal)
    line(
        192, "原定位误差组 PPO 多通过 34 次，提高 23.6 个百分点。新版仍有 5 次未停稳。"
    )
    chart(210, "rates")
    block(
        415,
        "先把两个问题分开",
        "左图比较两个完整版本。指垫、接触参数、轨迹、训练及判据一起变化，只能评价组合效果。",
        "右图在新版裸指逆运动学控制器中仅改变闭合下探量。增加 0.8 mm 后，严格通过数从",
        "31 增至 47。这是支持闭合阶段改动的直接证据。",
    )
    block(
        537,
        "试验如何配对",
        "初态 190000 至 190047。每轴初始偏移均匀分布在 ±0.45 mm，再独立叠加 ±0.18 mm",
        "测量偏差。初始偏航覆盖 ±180°。三种训练种子 11、22、33 各跑同一批 48 个初态。",
        "144 次结果只覆盖 48 个初态。另留 96 个初态做新版本复测，未用于调参。",
    )
    block(
        665,
        "适用边界",
        "滑动摩擦均为 1.2。新版将滚动摩擦参数从 0.002 m 提高到 0.0045 m。恢复旧值后，",
        "五种方法共 528 次全部失败。该参数未经真机测量，不能把结果外推到实际瓶盖。",
    )
    page(
        2,
        "旧版失败发生在什么时候",
        "同一初态和训练种子逐条对照。每个色块是一对试验，横轴为初态编号减 190000。",
    )
    chart(135, "pairs")
    block(
        338,
        "39 次旧失败中有 38 次恢复",
        "旧版失败全部出现首次离台后再次接触。新版 144 次均保持离台，原有 105 次成功中",
        "101 次保留，4 次退步，另有 1 次两版均失败。新增失败与遗留失败均未达到停稳要求。",
    )
    table(
        427,
        [46, 220, 373],
        [
            ["样本 190000，种子 11", "旧版圆垫", "新版原装指尖"],
            ["首次离台", "92 ms", "196 ms"],
            ["离台后再次接触", "有", "无"],
            ["最终角度", "365.38°", "366.14°"],
            ["换位次数（拇、食、中）", "15 / 16 / 16", "20 / 20 / 20"],
            ["严格判定", "失败", "通过"],
        ],
    )
    block(
        641,
        "为什么最终角度会掩盖失败",
        "旧版这个样本已经转满一圈，末段角速率也只有 0.0012 rad/s。若只检查终点，短暂回碰",
        "就会漏检。验收从首次脱离开始逐步查接触数，即使接触载荷为零也计入。首次离台晚",
        "本身不能证明更稳，关键证据是后续的接触记录。",
    )
    page(
        3,
        "修复抓取起点和闭合动作",
        "目标是在承力建立之前抑制瓶盖弹离，并在抬升期间将偏移逐步收回。",
    )
    block(
        151,
        "01   用原始末节表面求接触点",
        "旧版使用半径 4 mm 的球形指垫。新版移除额外几何体，重新拟合固定安装位置与十个",
        "指关节的起始角。用指尖到盖壁的有符号距离求最近点，将径向、切向和竖直位移组成",
        "九维目标，通过阻尼逆运动学求关节增量。轨迹规划用独立数据，仿真时瓶盖自由运动。",
    )
    block(
        268,
        "02   用测量位置修正预抓",
        "预计算中心轨迹和沿 X、Y 各偏移 0.45 mm 的轨迹。以测量位置除以 0.45 mm 为权重，",
        "将两条偏移轨迹相对中心的差量叠加到中心轨迹。抬升分 16 步收回偏移，目标高度 6 mm。",
        "旧版也有偏移补偿。新版按原装网格重算轨迹，同时让位置偏差持续进入策略观测。",
    )
    table(
        373,
        [46, 162, 327],
        [
            ["时段", "动作", "关键目标"],
            ["0 至 110 ms", "边闭合边下探", "开口起点抬高 0.8 mm 后收拢"],
            ["110 至 180 ms", "保持夹持", "避免一闭合就进入抬升"],
            ["180 至 500 ms", "抬升与回中", "逐步回收初始偏移"],
            ["500 至 600 ms", "过渡到旋转", "从 0.60 s 开始计角"],
        ],
    )
    block(
        553,
        "03   只改变下探量的结果",
        "裸指基线去掉下探后，33/48 在离台后未回碰，严格通过 31/48。恢复下探后两项分别为",
        "48/48 和 47/48。配对结果为 31 次持续通过、16 次恢复、1 次持续失败，没有新增失败。",
        "下探改变指尖目标位置，未向瓶盖施加额外外力。0.8 mm 是本次测试值，未证明全局最优。",
    )
    block(
        678,
        "托台是否影响结果",
        "单独将托台半径从 9 mm 恢复至 24 mm，裸指基线通过 48/48。此组没有发现必须依赖",
        "窄托台才能通过的证据。两组均采用较高滚动摩擦参数。",
    )

    page(
        4,
        "两指承力，一指回摆",
        "第六个旋转周期的法向力来自 PPO 种子 11、初态 190000 的 2 ms 采样记录。",
    )
    chart(127, "force")
    block(
        333,
        "04   让回摆窗口错开",
        "一个周期 360 ms，三指相位相差 120 ms。每指在自身相位 0.71 至 0.94 之间逐步卸载、",
        "回摆、再接触。夹持阶段径向目标压入 0.23 mm，卸载时最大目标间隙 1 mm。其他两指",
        "沿连线相向夹持，通过雅可比转置补偿关节目标。指力由接触求解器计算。",
    )
    block(
        452,
        "05   让策略微调轨迹",
        "每周期策略给出三个限幅在 ±1 的残差。用高度系数叠加竖直轨迹差量，夹持控制量为",
        "4.5 加 0.35 倍夹持残差，切向系数控制 0.320 至 0.326 两条参考轨迹的差量。夹持控制",
        "量不等于指尖实测牛顿数。横向观测含固定偏差，姿态、盖高和法向力来自仿真。",
    )
    block(
        573,
        "训练变化",
        "PPO 和 SAC 各由 2,048 步增至 2,560 步，训练时加入定位偏差。CEM 用 8 代、每代",
        "16 个候选搜索线性策略。奖励惩罚高度、角度、倾斜误差与提前失败，末段奖励严格通过。",
        "错相和残差控制沿用旧版思路，尚未单独消融，无法计算各自贡献的百分点。",
    )
    block(
        691,
        "怎样确认三指都在工作",
        "每次回摆须卸载至少 20 ms、回扫超过 0.10 rad，同时另两指各承力超过 1 mN。每指",
        "估算正功须超过 0.05 mJ。连续三次换位必须覆盖三指，防止一指始终被动搭靠。",
    )
    page(
        5,
        "渐变减小制动冲击，仍有停稳失败",
        "逆运动学基线在 7.80 s 复制同一物理状态。只改变过渡方式，两支的末态目标完全相同。",
    )
    block(
        152,
        "06   分开测量制动初期与最终保持",
        "旧版直接切换至周期起点。新版从周期末目标线性过渡至第 7 个采样目标，再保持 256 ms。",
        "下表比较新版立即切到同一保持目标和用 64 ms 渐变。峰值为前 64 ms 角速率峰值的",
        "跨样本中位数，单位 rad/s。每台机器各 48 对，均使用 MuJoCo 3.17.0。",
    )
    a, b = brake("brake_pairs.json"), brake("brake_windows.json")

    def row(label, t):
        return [
            label,
            f"{t[2]:.3f}",
            f"{t[3]:.3f}",
            f"{t[4]}/48",
            f"{t[0]}/48   {t[1]}/48",
        ]

    table(
        254,
        [46, 175, 268, 355, 437],
        [
            ["环境", "立即峰值", "渐变峰值", "峰值下降", "通过数 立即 / 渐变"],
            row("Linux / NumPy 2.2.6", a),
            row("Windows / 2.5.4", b),
        ],
    )
    block(
        376,
        "训练机渐变分支逐例复现原基线转角",
        "两台机器每对试验均降低初期峰值，各自通过总数不变。平台间结果不一致，原因尚未隔离。",
        "训练机立即切换失败于 190018，渐变失败于 190029。此对照没有测出总成功率收益。",
    )
    line(470, "新版 PPO 原误差组的全部失败", 15, col=teal)
    rows = [["种子", "初态", "终角", "角速率 rad/s", "线速率 mm/s"]]
    for i, r in enumerate(new):
        if not r["ok"]:
            rows.append(
                [
                    str((11, 22, 33)[i // 48]),
                    str(r["sample"]),
                    f"{r['spin']:.2f}°",
                    f"{r['speed']:.4f}",
                    f"{r['slip'] * 1000:.3f}",
                ]
            )
    table(490, [46, 126, 235, 329, 452], rows)
    line(
        695,
        "末 200 ms 取峰值。5 次线速率都超过 3 mm/s，其中 3 次角速率也超过 0.1 rad/s。",
    )
    line(
        719, "下一步应根据线速率反馈调整保持姿态，重点复测跨种子重复失败的初态 190023。"
    )
    page(
        6,
        "对照结果与复核路径",
        "主实验 4,092 次，另有下探与托台对照各 48 次。此次制动分支按平台单独统计。",
    )
    rows = [["条件", "固定", "逆运动学", "PPO", "SAC", "CEM"]]
    for label, key in zip(
        ["标准定位", "原误差组", "新误差组", "大偏移", "增重 40%", "旧滚动参数"],
        ["main", "sensor", "new", "wide", "heavy", "roll"],
    ):
        rows.append(
            [label]
            + [
                f"{stats[m][key]['passed']}/{stats[m][key]['n']}"
                for m in ("fixed", "base", "ppo", "sac", "cem")
            ]
        )
    table(138, [46, 170, 245, 327, 410, 494], rows)
    block(
        373,
        "怎样读这组结果",
        "固定轨迹重复零偏移时录制的关节目标。新误差组中它已通过 94/96，学习方法没有一致",
        "优势。单独把真实位置偏移扩大到 ±1.5 mm 且测量准确时，逆运动学通过 30/32，PPO",
        "三次均通过 32/32。这个结果不能代表大偏移与测量偏差同时存在的场景。",
    )
    block(
        494,
        "判据变化和复核范围",
        "旧版 16 周期、6.68 s，每指至少 15 次换位。新版 20 周期、8.12 s，每指至少 19 次，",
        "新增旋转段任意 100 ms 净进度为正。两版都要求净转角 360° 至 370°、最大回退小于 1°、",
        "首次脱离后不得回碰。历史对照按各版原判据计算，未对旧轨迹套用新版判据。",
    )
    block(
        615,
        "复核数据与命令",
        "在 hands-rl 下运行 python bare_audit.py 复核新版对照及 33 条轨迹。旧版明细见 air，",
        "新版见 bare_turn，两者均按 ppo_训练种子_sensor.json 和 sample 字段匹配。",
        "repair_brake.py 生成制动分支数据。repair_report.py 复核计数并生成本报告和对比图。",
    )
    line(
        739,
        "代码入口    air_turn.py    /    bare.py    /    bare_train.py    /    test_bare.py",
        10,
        col=gray,
    )
    c.save()


if __name__ == "__main__":
    report()
