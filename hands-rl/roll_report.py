"""Generate the bilingual comparison graphic and Chinese reproducible study."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from roll_audit import METHODS, OUT, audit, read

navy = "#112e49"
teal = "#007368"
orange = "#a64524"
gray = "#496178"
blue = "#25599a"


def comparison(stats):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.subplots_adjust(left=0.12, right=0.96, top=0.77, bottom=0.16, wspace=0.69)
    for ax, title, items, total in [
        (
            axes[0],
            "Held-out localization error",
            [
                (label, stats[k]["blind"]["passed"], stats[k]["blind"]["n"])
                for k, label in zip(METHODS, ["Fixed", "IK", "PPO", "SAC", "CEM"])
            ],
            100,
        ),
        (
            axes[1],
            "IK controls on 48 original states",
            [
                (label, stats["ablate"][k], 48)
                for label, k in [
                    ("Old mount", "mount"),
                    ("Mount only", "pose_only"),
                    ("No lift feed", "feed"),
                    ("Old pinch", "gain"),
                ]
            ]
            + [("Full IK", 48, 48)],
            48,
        ),
    ]:
        ax.set_title(
            title, fontsize=14, fontweight="bold", loc="left", color=navy, pad=18
        )
        for i, (label, n, count) in enumerate(items):
            v = n / count * 100
            ax.barh(i, 100, height=0.63, color="#edf1f5")
            ax.barh(
                i, v, height=0.63, color=teal if label in ("PPO", "Full IK") else blue
            )
            ax.text(
                103,
                i,
                f"{n}/{count}",
                va="center",
                color=navy,
                weight="bold",
                fontsize=11,
            )
        ax.set(
            xticks=[0, 25, 50, 75, 100],
            yticks=range(5),
            yticklabels=[i[0] for i in items],
            xlabel="Strict success (%)",
            xlim=(0, 130),
            ylim=(4.5, -0.5),
        )
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=gray, pad=6)
    fig.savefig(OUT / "comparison.png", dpi=180)
    plt.close(fig)


def report():
    stats = audit()
    comparison(stats)
    pdfmetrics.registerFont(
        TTFont("cn", os.getenv("REPORT_FONT", "C:/Windows/Fonts/simhei.ttf"))
    )
    c = Canvas(str(OUT / "report.pdf"), pagesize=(600, 820), invariant=1)
    c.setTitle("ORCA | 低滚动摩擦下的三指控制和 PPO 对照")
    c.setAuthor("Aitachi")

    def line(y, s, size=11, x=36, col=navy):
        assert x + pdfmetrics.stringWidth(s, "cn", size) < 575, s
        c.setFillColor(col)
        c.setFont("cn", size)
        c.drawString(x, 820 - y, s)

    def block(y, title, *lines):
        line(y, title, 15, col=teal)
        for i, s in enumerate(lines):
            line(y + 26 + i * 19, s)

    def page(i, title, sub):
        if i > 1:
            c.showPage()
        c.bookmarkPage(f"p{i}")
        c.addOutlineEntry(title, f"p{i}")
        line(36, "AITACHI   /   ORCA V2     +     MUJOCO 3.17.0", 10, col=teal)
        line(36, "ROLLING   /   0.002 m", 10, 452, gray)
        line(81, title, 23)
        line(110, sub, 11, col=gray)
        c.setStrokeColor("#bdd1d8")
        c.line(36, 54, 564, 54)
        line(
            790,
            "Aitachi-Hand     /     hands-rl    /    roll2      +      Simulation only",
            10,
            col=gray,
        )
        line(790, f"0{i}  /  06", 10, 517, gray)

    def table(y, cols, rows):
        for i, row in enumerate(rows):
            c.setFillColor(navy if i == 0 else ("#e6f2f2" if i % 2 else "#f5f8fb"))
            c.rect(36, 820 - y - i * 28 - 27, 528, 27, fill=1, stroke=0)
            for j, (x, v) in enumerate(zip(cols, row)):
                assert (
                    x + pdfmetrics.stringWidth(v, "cn", 10.5) < (cols + [565])[j + 1]
                ), v
                line(y + 18 + 28 * i, v, 10.5, x, "white" if i == 0 else navy)

    def cell(m, k):
        v = stats[m][k]
        return f"{v['passed']}/{v['n']}"

    page(
        1,
        "低滚动摩擦下，三指如何完成一整圈",
        "原装 ORCA 指尖  /  固定手腕与手臂  /  滑动摩擦 1.2  /  无附加指垫",
    )
    line(161, "99.0%    PPO 留出组严格通过率", 21, col=teal)
    line(
        192,
        "三个训练种子各通过 99/100。固定轨迹通过 95/100，无学习的逆运动学控制器通过 98/100。",
    )
    c.drawImage(str(OUT / "comparison.png"), 30, 416, 540, 180)
    block(
        443,
        "判断一    主要收益来自接触位置",
        "左图为独立初态，右图为原定位误差组。原安装位置配合新夹持及竖直补偿仍为 0/48。",
        "改变固定安装位置并重新求解姿态后，即使用旧夹持且无竖直补偿，也达到 46/48。",
        "腕臂在运行期间不动。若实际装配不能平移，本结果不能直接套用。",
    )
    block(
        566,
        "判断二    旧参数下的零通过已经复测",
        "旧版在 0.002 m 下五种方法为 0/528。新版本相同初态和测量误差下为 525/528。",
        "48 个初态重复用于不同方法和训练种子，合计次数不能视为独立初态数量。",
    )
    block(
        672,
        "首页回放    PPO 11  /  初态 330000",
        "离台后零回碰，三指各换位 20 次，8.12 s 内转过 363.43° 并保持。末段峰值角速率",
        "0.0078 rad/s、线速率 0.270 mm/s。完整记录见 ppo_11_blind.npz。",
    )
    page(
        2,
        "从支撑丢失定位到固定安装位置",
        "用每步接触和角度记录判断失效顺序，再分别撤回安装、夹持与竖直补偿。",
    )
    block(
        153,
        "为什么旧轨迹会失效",
        "在低滚动阻力下，第三指回摆时需要另外两指持续承力。沿用原安装位置时，48 个初态",
        "都出现不足两指承力，只有 23 个离台后未回碰，中位转角约 65°。提前终止也计失败。",
        "只加大夹持无法保证接触方向合适。改变固定基座与盖的相对位置后，重新求逆运动学，",
        "同一圈中指尖沿不同的网格区域运动，能够更稳定地维持两处受力。",
    )
    table(
        278,
        [46, 216, 303, 405],
        [
            ["无学习对照", "通过数", "中位转角", "主要观察"],
            ["旧安装，其他用新版", "0/48", "64.96°", "48 次丢失双指支撑"],
            ["新安装，旧夹持，无竖直补偿", "46/48", "362.24°", "2 次停稳失败"],
            ["新安装，去掉竖直补偿", "41/48", "366.84°", "7 次线速率超限"],
            ["新安装，夹持恢复 4.5", "41/48", "360.75°", "7 次未转满"],
            ["新安装，立即切换保持目标", "48/48", "364.69°", "本组通过数相同"],
            ["完整逆运动学控制", "48/48", "364.71°", "全部通过"],
        ],
    )
    block(
        517,
        "具体如何改",
        "相对上一版，固定安装位置沿 X、Y、Z 分别平移 +3.0、-1.7、+0.5 mm。闭合下探",
        "0.8 mm，抬升分 16 步回中。三指错开 120 ms。沿两支撑指连线的夹持补偿从 4.5 调至",
        "6.5，经雅可比转置转成关节目标。这个数不是实测指力，验收仍限制峰值低于 6 N。",
    )
    block(
        643,
        "为什么要一起验证",
        "竖直轨迹按相位乘 0.15 mm，并非每周期固定抬高 0.15 mm。它与夹持存在交互，单独",
        "恢复旧夹持或去掉竖直补偿都比同时撤掉二者少通过 5 次。因此不能相加估计单项贡献。",
        "所有主结果沿用多点碰撞求解器、2 ms 步长和原始指尖网格。",
    )

    page(
        3,
        "PPO 方法论：把可控动作和验收分开",
        "相同机构、相同初态、相同终局判据。先建立可工作的基线，再估计学习带来的增量。",
    )
    block(
        154,
        "第一步    先把任务交给控制器跑通",
        "固定轨迹只回放零偏移时记录的十关节目标。逆运动学基线使用首次定位与实时夹持补偿。",
        "让两者用同一个新安装位置，防止把几何改变计成学习收益。训练初态与留出集分离。",
    )
    block(
        255,
        "第二步    只学习三项残差",
        "每周期 360 ms，最多 20 次策略决策。观测依次为周期进度、高度误差、目标角度误差、",
        "带偏差的横向坐标、两项姿态及三指法向力。每周期目标增加 18.25°，高度参考 186 mm。",
        "三个输出限制在 ±1。高度按 0.04 mm 的轨迹差量修正，夹持为 6.5 + 0.35f，切向行程",
        "使用 0.320 与 0.322 两条路径的差量。策略只给关节控制器输入，不指令瓶盖自由关节。",
    )
    block(
        394,
        "第三步    按真实失败设计奖励",
        "每周期起始奖励 1，扣除归一化高度和角度绝对误差的 0.55 倍和 0.48 倍，以及倾斜项。",
        "回碰、异常接触、高度或姿态越界提前失败扣 8。严格通过加 8，另扣离 365° 的偏差。",
        "新增终局扣分取 3 与下式中较小的值。两项峰值均使用末 200 ms 内的三维速度范数。",
    )
    line(514, "角速率峰值 / 0.1 rad/s   +   线速率峰值 / 0.003 m/s", 13, col=teal)
    block(
        560,
        "第四步    用同预算检验假设",
        "两层各 32 单元，折扣 0.96，学习率 0.0005，每轮采样 128 步，批量 32，更新 6 轮。",
        "PPO 和 SAC 各 2,560 个决策步。CEM 每代 16 组候选，保留前 4 组，共 8 代。",
        "去掉终局速度扣分另训三个 PPO，同时把原策略直接接入新控制器。下页列出实测差额。",
    )
    block(
        685,
        "第五步    对照回放和部署差异",
        "奖励只影响训练，统计独立使用 bare.score。保存逐次结果、策略、原误差组动作和首例",
        "原始轨迹。用独立导出的网络检查跨平台闭环表现，不能只看精选 GIF。",
    )
    page(
        4,
        "五组任务与 PPO 奖励对照",
        "表格为严格通过数 / 总数。训练种子 11、22、33 各自复用同一组初态，未做显著性推断。",
    )
    table(
        134,
        [46, 166, 245, 329, 410, 494],
        [["场景", "固定轨迹", "逆运动学", "PPO", "SAC", "CEM"]]
        + [
            [title] + [cell(m, g) for m in METHODS]
            for title, g in zip(
                ["原定位误差", "留出误差", "标准位置", "大偏移", "增重 40%"],
                ["sensor", "blind", "main", "wide", "heavy"],
            )
        ],
    )
    block(
        342,
        "哪些初态更难",
        "原组与留出组每轴初始偏移 ±0.45 mm，测量另加 ±0.18 mm 固定偏差。标准位置去掉",
        "测量偏差，大偏移改为 ±1.5 mm，增重组质量和惯量乘 1.4。后两组均无测量偏差。",
        "大偏移组固定轨迹只有 5/32，逆运动学为 32/32。反馈的收益在该组比在小偏移时明显。",
    )
    table(
        446,
        [46, 252, 357, 451],
        [["新版控制器上的策略", "原误差组", "新留出组", "留出逐种子"]]
        + [
            [
                title,
                cell(m, "sensor"),
                cell(m, "blind"),
                " / ".join(map(str, stats[m]["blind"]["by_seed"])),
            ]
            for title, m in zip(
                ["上版 PPO 直接迁移", "去掉速度扣分重训", "新版 PPO"],
                ["previous", "no_penalty", "ppo"],
            )
        ],
    )
    diff = 297 - stats["no_penalty"]["blind"]["passed"]
    block(
        604,
        "不要把单次领先解释为普遍收益",
        f"新 PPO 相对去掉速度项重训的通过数差为 {diff:+d}/300，相对迁移旧策略多通过 1/300。",
        "旧版到新版的大幅改善主要由接触几何解释。三个种子不足以确认奖励项有稳定优势。",
        "留出组 PPO 仍有三次失败。种子 11 的 330006 短时仅一指承力，种子 22 的 330041",
        "和种子 33 的 330025 末段线速率分别达 3.326 和 3.642 mm/s。",
    )
    page(
        5,
        "还原五次停稳失败",
        "按旧版 0.0045 m 环境加载原 PPO，五次转角与旧归档逐条一致。再按相同样本复测新版。",
    )
    rows = [["种子 / 初态", "旧峰值", "旧末帧", "峰值时刻", "新峰值", "新判定"]]
    for r in read("legacy"):
        t = r["original"]
        u = read(f"ppo_{r['seed']}_sensor")[r["sample"] - 190000]
        rows.append(
            [
                f"{r['seed']} / {r['sample']}",
                f"{1000 * t['slip']:.3f}",
                f"{t['last_mm_s']:.3f}",
                f"{t['peak_ms']} ms",
                f"{1000 * u['slip']:.3f}",
                "通过",
            ]
        )
    table(144, [46, 174, 255, 337, 433, 510], rows)
    line(
        337,
        "速度单位为 mm/s。时刻从仿真开始计算。五条记录来自四个初态，190023 在两个种子下失败。",
        10,
        col=gray,
    )
    block(
        380,
        "最后一帧为何会误导",
        "旧版五例在 8.12 s 时都低于 3 mm/s，但保持阶段出现过短暂的速度峰值，其中三例也",
        "超过角速率阈值。旧版的制动过渡在 7.864 s 结束，峰值都在之后。最终转角和末帧",
        "均无法揭示这类失稳。本次保留逐步验收窗口，未放宽门槛。",
    )
    block(
        505,
        "只延长刹停能否解决",
        "固定旧模型输出，把 64 ms 过渡缩为一步，种子 22 的 190023 和种子 33 的 190040",
        "恢复。延长至 128 ms，恢复的是种子 33 的 190023 和 190040。两种方式各救回两次。",
        "这组对照只覆盖原失败样本，不用于推算总体通过率。",
    )
    block(
        632,
        "新版为何有改善",
        "换位时两指承力更稳定，夹持与竖直轨迹一起修正，减少进入保持前的偏离。撤回竖直",
        "补偿时，基线有 7 次末段线速率超限。新版完整组合复测五例均通过，但物理参数也从",
        "0.0045 m 回到 0.002 m，不能把单例恢复归因于某一项奖励。",
    )

    page(
        6,
        "Linux 和 Windows 的差异来自哪里",
        "旧基线初态 190000。相同 MuJoCo 3.17.0，Linux 使用 Python 3.10、Windows 使用 3.13。",
    )
    table(
        142,
        [46, 269, 367, 456],
        [
            ["逐步隔离变量", "Linux", "Windows", "首次差异"],
            ["各平台从源码编译并闭环", "0.363", "3.814", "第 1 步"],
            ["共享初态和全部关节命令", "0.363", "1.587", "第 38 步"],
            ["再共享同一编译模型", "0.363", "0.215", "第 38 步"],
        ],
    )
    line(
        281,
        "数值为末 200 ms 峰值线速率（mm/s）。首次差异指与 Linux 参考轨迹的关节与盖位姿首次非零差。",
        10,
        col=gray,
    )
    block(
        324,
        "证据一    编译后的接触数据影响结果",
        "原始网格顶点一致。保持 Windows 预抓轨迹不动，单独替换 Linux 编译的多边形数据，",
        "样本 190000 从 3.814 降到 0.876 mm/s。单换网格图或包围盒树仍为 3.814 mm/s。",
        "在 Windows 上旧基线由 41/48 变成 48/48，新基线从 46/48 变为 47/48。此交换只做",
        "诊断。发布结果使用本平台自然编译的模型，未替换碰撞数据。",
    )
    block(
        467,
        "证据二    浮点差异在接触后放大",
        "同一编译模型与完全相同的命令下，Linux 复放逐步一致。首次指尖受力在第 37 步，",
        "Windows 在第 38 步出现差异，第 43 步位姿最大绝对分量差超过 0.00001。只将预抓",
        "首帧第一关节改变 ±1e-14 rad，峰值也变化。尚未定位具体 CPU 指令或编译选项。",
    )
    block(
        590,
        "使用同一份 PPO 权重复核",
        "将三套网络导出为 NumPy，逐种子在 100 条随机观测上与原网络核对，绝对容差 1e-6。",
        "Linux 通过 48、46、47 次，Windows 通过 47、48、48 次，均超过 90%。两平台失败",
        "样本不同。原生训练框架结果另计，不能要求两条浮点轨迹逐步完全一致。",
    )
    line(
        715,
        "复核入口    roll_audit.py  /  roll_diag.py  /  roll_portable.py  /  roll_mesh.py",
        10,
        col=teal,
    )
    line(
        737,
        "判据和模型哈希见 roll2/README.md。统计由 summary.json 与逐次记录生成。",
        10,
        col=gray,
    )
    c.save()


if __name__ == "__main__":
    report()
