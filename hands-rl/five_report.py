"""Build the Chinese evidence report from verified results, Windows YaHei fonts."""

from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from five_audit import OUT, get

S = get("summary")
for name, suffix in [("reg", ""), ("bold", "bd")]:
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/msyh" + suffix + ".ttc"))
C = Canvas(str(OUT / "ORCA-five.pdf"), pagesize=(595, 842), invariant=True)
C.setTitle("ORCA 三指空中转盖 | 五项控制实验")
C.setAuthor("Aitachi-Hand")
ink = "#132F47"
gray = "#486277"
teal = "#007569"
rust = "#A2442B"


def label(x, y, t, n=10, c=ink, b=False):
    C.setFillColor(c)
    C.setFont("bold" if b else "reg", n)
    C.drawString(x, 842 - y, str(t))


def rect(x, y, w, h, c):
    C.setFillColor(c)
    C.rect(x, 842 - y - h, w, h, fill=1, stroke=0)


def page(no, t, sub):
    global y
    label(43, 36, "AITACHI    /    ORCA HAND     +     实验记录  04", 9, teal, True)
    label(462, 36, "仿真研究    •    初稿", 9, gray)
    rect(43, 49, 509, 1, "#D4E0E6")
    label(43, 86, t, 21, ink, True)
    label(43, 111, sub, 10, gray)
    rect(43, 790, 509, 1, "#D4E0E6")
    label(
        43,
        812,
        "原装远端网格    /    腕臂固定    /    8.12 秒    /    严格通过率",
        9,
        gray,
    )
    label(507, 812, f"{no}  /  5", 10, teal, True)
    C.bookmarkPage(str(no))
    C.addOutlineEntry(t, str(no))
    y = 132


def end():
    print(y)
    assert y < 788
    C.showPage()


def head(t):
    global y
    label(43, y + 15, t, 13, teal, True)
    y += 25


def para(t):
    global y
    p = Paragraph(
        t,
        ParagraphStyle(
            "story",
            fontName="reg",
            fontSize=10.6,
            leading=17.3,
            wordWrap="CJK",
            textColor=ink,
        ),
    )
    _, h = p.wrap(508, 800)
    p.drawOn(C, 43, 842 - y - h)
    y += h + 11


def table(widths, rows):
    global y
    for i, row in enumerate(rows):
        x = 43
        rect(x, y, 509, 24, ink if i == 0 else ("#EDF5F5" if i % 2 else "#F6F8FB"))
        for w, t in zip(widths, row, strict=True):
            assert (
                pdfmetrics.stringWidth(str(t), "bold" if not i else "reg", 9.5) < w - 6
            ), (w, t)
            label(x + 5, y + 16, t, 9.5, "white" if i == 0 else ink, i == 0)
            x += w
        y += 24
    y += 12


def hits(k):
    return S[k]["hits"]


def rate(k):
    return f"{100 * hits(k) / S[k]['n']:.2f}%"


def change(k):
    return f"{S[k]['pp']:+.2f}"


page(
    1,
    "五种干预，哪一种能让瓶盖转满并停稳？",
    "比较同一批初态的成功与失败变化。每个方案独立评估，组合结果另列。",
)
head("优先验证方案四。全工况仍未达到 90%")
para(
    "对每轮少转的角度和下滑量做补偿，MuJoCo 通过数从 455 增至 500。两批分别增加 22 和 23 例。收益集中在滚动阻力较大的条件，六角盖没有通过。把前四项全部开启只通过 480 例。"
)
names = [
    "实时轮廓重算",
    "过角与接指预压",
    "分指迭代调压",
    "角度与下滑补偿",
    "按摩擦标定代理",
    "前四项同时开启",
]
keys = ["1", "2", "3", "4", "5", "1234"]
table(
    [130, 76, 76, 76, 76, 75],
    [["干预", "原通过数", "新通过数", "新通过率", "救回 / 损失", "差值 pp"]]
    + [
        [
            name,
            S[k]["base"],
            hits(k),
            rate(k),
            f"{S[k]['gain']} / {S[k]['loss']}",
            change(k),
        ]
        for name, k in zip(names, keys)
    ],
)
para(
    "每行分母都是 700。前四项对照为同一动态轮廓控制器，含原有分指均压。第五项对照为 PyBullet 固定参数动态回放，已经启用角度调速。pp 表示百分点。"
)
head("按直径重抽得到的配对差值区间")
for k, name in zip(keys, names):
    a, b = S[k]["interval"]
    label(44, y + 14, name, 9.5)
    rect(292, y, 1, 20, "#A3B6BF")
    rect(292 + a * 11, y + 9, max(0.8, (b - a) * 11), 2, teal if a > 0 else gray)
    rect(289 + S[k]["pp"] * 11, y + 6, 7, 8, teal if a > 0 else rust)
    label(434, y + 14, f"[{a:+.2f},  {b:+.2f}]", 9, gray)
    y += 23
y += 8
para(
    "每次重抽保留直径内的形状、摩擦与初态。仅有 7 个直径簇，区间是描述性证据。方案四的场景级配对检验通过多重校正，但按直径做精确符号翻转检验得到 p = 0.0625，跨尺寸结论仍有限。"
)
end()

page(
    2,
    "接触几何与分指压力",
    "方案一至三分别改变反馈频率、交接时的闭合量和逐指载荷记忆。",
)
head("01    每 36 ms 重新预测接触点")
para(
    "原控制器每 360 ms 更新一次轮廓。将周期分成 10 段，读取延迟 20 ms 的偏航，预测接下来 18 个物理步的轮廓，用接触雅可比把径向偏差映射成关节增量。单次径向修正限制为 ±0.27 mm，前 5 步平滑过渡。"
)
para(
    "救回 4 例却损失 5 例。Windows 端 15 次仿真共记录 2,712 次控制更新，P50、P95、P99 为 0.124、0.276、0.598 ms，最大 4.834 ms。计时排除了物理计算、真实采集和通信。提高频率没有解决接触法线突然跳变。"
)
head("02    提前在承力指上建立压力")
para(
    "对六角盖以六倍相对方位的余弦估计接触风险，承力区增加 0.075 至 0.160 mm 压入量，释放区逐步归零。其余形状只在重新落指时最多增加 0.045 mm。该方案保持原有换指顺序，检验同一路径上加压的效果。"
)
para(
    "净损失 22 例。低摩擦从 74 降至 61，满时长后角度越界由 20 增至 34。六角盖 0/140。下一步应把选哪两根手指支撑作为决策变量，提前验算摩擦锥和关节余量。"
)
head("03    为三根手指分别记住受力偏差")
para(
    "把上一轮可见的力信号按换指相位对齐。承力阶段以 0.75 N 为参考，保留 55% 上轮记忆，按 0.055 mm/N 累加，限幅 ±0.075 mm 并做九点平滑。释放时不追力。"
)
para(
    "峰值力达到 6 N 的次数由 18 降到 11，提前中断由 203 降至 191。满时长但未停稳却从 8 增至 20。压力修正存在取舍，宜在制动前消退并检查各指的切向滑动。"
)
table(
    [148, 90, 90, 90, 91],
    [["形状（各 140 例）", "原反馈", "方案一", "方案二", "方案三"]]
    + [
        [n, *[S[k]["shape"][i] for k in "0123"]]
        for i, n in enumerate(["圆柱", "64 边近圆", "1% 椭圆", "4% 椭圆", "正六角"])
    ],
)
end()


page(
    3,
    "为什么角度与下滑补偿有效",
    "方案四在每轮结束后分别估计角度损失与高度漂移，再修正下一轮的指尖行程。",
)
head("控制律与作用范围")
para(
    "以每轮 18.25° 为目标。把实测角度缺口限幅到 ±1.2°，用 0.65 的历史权重平滑。将其与剩余轮次均摊的累计误差相加，限制旋转增量系数在 −0.65 至 1.4 之间。下滑量以米计，乘 4,800 后限幅到 −1 至 2，乘以原竖直轨迹基向量。首轮保持原指令。"
)
para(
    "该方案修改关节参考轨迹，未改变摩擦参数、判分或物体动力学。完成全时长却角度不合格的例数从 20 降至 4，提前结束从 203 降至 173。双指承力不足仍有 192 例。失效标签可重叠。"
)
head("收益主要集中在高滚动阻力")
table(
    [149, 90, 90, 90, 90],
    [["滑动 / 滚动参数", "原反馈", "方案四", "净增", "通过率"]]
    + [
        [
            s,
            S["0"]["friction"][i],
            S["4"]["friction"][i],
            S["4"]["friction"][i] - S["0"]["friction"][i],
            f"{S['4']['friction'][i] / 1.4:.1f}%",
        ]
        for i, s in enumerate(
            ["1.2 / 2 mm", "1.2 / 1.5 mm", "1.1 / 2 mm", "1.0 / 2 mm", "1.2 / 3 mm"]
        )
    ],
)
para(
    "每行 140 例。净增 45 例中，37 例来自滚动参数 3 mm 的组。滑动系数 1.0 下从 74 增到 80。按直径分组，30 mm 减少 1 例，31 mm 不变，尚不能说大盖问题已解决。"
)
head("第三批新初态验证与拆分")
table(
    [168, 82, 82, 86, 91],
    [["方法（每组 350 例）", "通过", "通过率", "救回 / 损失", "差值 pp"]]
    + [
        [n, hits(k), rate(k), f"{S[k]['gain']} / {S[k]['loss']}", change(k)]
        for n, k in zip(
            [
                "原反馈",
                "只补转角",
                "只补高度",
                "联合补偿",
                "冻结 PPO，原反馈",
                "冻结 PPO，联合补偿",
            ],
            [
                "fresh_0",
                "fresh_stroke",
                "fresh_lift",
                "fresh_4",
                "fresh_0_ppo",
                "fresh_4_ppo",
            ],
        )
    ],
)
para(
    "最后两行以同一冻结策略为对照，仅使用上一轮的种子 11。未重新训练策略。联合补偿优于任一单项，尚不能据此证明算法之间存在普遍的协同效应。"
)
end()

page(
    4,
    "跨引擎标定与联合复测",
    "方案五只改变 PyBullet 代理响应，保持来源控制器、初态及回放时钟一致。",
)
head("校准与验证分离")
para(
    "在 26、28、30 mm 三种尺寸和四种非六角轮廓上选取 60 个校准场景。每例比较六组代理接触刚度、阻尼、质量和径向偏置。按摩擦档汇总严格通过、净空、双指接触和相对源轨迹的角度、高度及峰值力偏差。选定后锁定参数，在两批新初态上测试，包括六角盖。"
)
table(
    [145, 85, 85, 92, 102],
    [
        ["代理参数", "刚度", "阻尼", "质量 g", "内移 mm"],
        ["原配置", 5000, 4, 15, 0.08],
        ["1.1 / 2 mm", 15000, 8, 25, 0.04],
        ["其余四档", 8000, 5, 25, 0.12],
    ],
)
head("同一组 700 个场景，两种来源与两种代理")
table(
    [169, 83, 86, 84, 87],
    [["来源 / 代理", "第一批", "第二批", "合计", "双引擎均过"]]
    + [
        [title, *S[k]["panel"], hits(k), S[k]["both"]]
        for title, k in zip(
            [
                "原反馈 / 原配置",
                "原反馈 / 新校准",
                "方案四 / 原配置",
                "方案四 / 新校准",
            ],
            ["B", "5", "J", "J5"],
        )
    ],
)
para(
    "新校准初测多过 2 例，复测少过 5 例。综合成功率从 17.00% 变为 16.57%。最明显的负向变化出现在滑动系数 1.1 的条件，从 30/140 降到 14/140。此处按仿真真实摩擦档分配代理，因此实际摩擦辨识误差还可能进一步影响结果。"
)
para(
    f"原配置下改用方案四的指尖轨迹，PyBullet 通过数从 119 变为 {hits('J')}，同一初态在两套引擎均通过的例数从 113 变为 {S['J']['both']}。要判断可移植性，应优先观察最后一列。"
)
head("这项验证能说明什么")
para(
    "第二引擎用三个独立动态凸包跟踪实测指尖变换，按约 20 ms 前的偏航误差调节节拍。瓶盖受重力和接触自由运动。未移植整手关节、肌腱、驱动器和通信链路。刚度与阻尼为代理设置，不等同于实物材料参数。"
)
end()

page(
    5,
    "验证边界与后续工程决策",
    "同一物理场景的多个控制器输出属于配对观测。所有结论限于当前仿真和设置。",
)
head("实验覆盖")
para(
    "直径 25 至 31 mm，圆柱、64 边近圆、短轴缩小 1% 和 4% 的椭圆及正六角，五组摩擦。每批每个组合有 2 个初态。两批主试验共 700 个场景，第三批 350 个新场景用于拆分与冻结策略。另有 60 个代理校准场景。所有方案已知轮廓、尺寸、初始朝向，沿用已标定安装姿态。"
)
para(
    "主试验 6 个 MuJoCo 组共 4,200 次，拆分组 6 × 350 次，PyBullet 有 4 × 700 次正式回放及 360 次校准回放。来源轨迹的重复生成不另算独立样本。随机种子、各项指标和对应编号保存在同目录 JSON 和 paired.csv。"
)
head("严格判据")
para(
    "腕臂固定，三指直接接触。每个完整试次 4,060 步，每步 2 ms。首次离台后无回碰，每步至少两指承力。每指有效交替换位至少 19 次，正功超过 0.05 mJ。指力低于 6 N，净转角 360° 到 370°，倒转小于 1°，100 ms 窗口内持续前进。另验离台高度和直立度，末 200 ms 的角速度与线速度峰值分别低于 0.1 rad/s 与 0.003 m/s。"
)
head("统计核验")
para(
    "逐例用原始指标重建通过标志并核对键值。按直径聚类重抽 30,000 次，报告 95% 描述区间。场景级双侧精确 McNemar 检验对五个主比较做 Holm 校正。方案四的调整后 p 约为 1.07 × 10^(-7)。簇级检验只有 7 个直径，统计把握有限。组合与第三批只作补充。"
)
head("下一项可证伪实验")
para(
    "六角盖在主对照中始终为零。保持该类别 20% 权重，即使其他四种形状全部成功，总体也只能达到 80%。若另外四种形状均通过，要达到 90% 至少还需 70/140 个六角盖成功。"
)
para(
    "优先比较面法线约束下的支撑指对切换与固定换指顺序。固定动作时间、力上限和初态，先评价首次过角前后的双指承力，再判整圈。跨引擎侧应先单独测量压入与卸载曲线、切向滑移和低速滚动衰减，再校准整条轨迹。未进行真机实验。"
)
end()
C.save()
