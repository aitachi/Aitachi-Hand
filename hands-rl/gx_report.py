"""Build the Chinese evidence report from verified results, Windows YaHei fonts."""

from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

from gx_stats import ALG, OUT, get

data = get("summary")
S = data["main"]
H = data["hex"]
R = data["rig"]
for name, suffix in [("reg", ""), ("bold", "bd")]:
    pdfmetrics.registerFont(TTFont(name, "C:/Windows/Fonts/msyh" + suffix + ".ttc"))
C = Canvas(str(OUT / "ORCA-general.pdf"), pagesize=(595, 842), invariant=True)
C.setTitle("ORCA 三指空中转盖 | 跨算法与几何泛化")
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
    label(43, 36, "AITACHI    /    ORCA HAND     +     实验记录  05", 9, teal, True)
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


names = ["纯反馈", "PPO", "SAC", "TD3", "TRPO", "随机阶段 PPO"]


def pct(x, n):
    return f"{100 * x / n:.2f}%"


def interval(v):
    a, b = v["interval"]
    return f"{a:+.2f} 至 {b:+.2f}"


page(
    1,
    "行程与高度补偿能跨算法复用吗？",
    "主试验    /    560 个配对场景 × 32 个控制配置    /    17,920 条轨迹",
)
head("四种残差策略的平均值都提高，尚无明确的算法赢家")
para(
    "相同初态下，冻结策略，单独切换补偿。TD3 开启后通过 928/1,680，比同场景纯反馈高 0.60 个百分点，配对区间为 −0.48 至 +1.61。四种策略与补偿后纯反馈的差值区间都包含零。"
)
table(
    [103, 69, 69, 62, 83, 123],
    [["控制器", "关闭", "开启", "差值", "转好 / 转差", "95% 区间（点）"]]
    + [
        [
            n,
            *[pct(x, v["n"]) for x in v["hits"]],
            f"{v['delta']:+.2f}",
            f"{v['wins']} / {v['losses']}",
            interval(v),
        ]
        for n, a in zip(names, ALG)
        for v in [S[a]]
    ],
)
head("补偿如何作用")
para(
    "基础控制器跟踪外轮廓，根据最近一周期指力分位数微调分指压力。新增补偿从第二周期起读取延迟姿态，将每周期 18.25° 的目标与实际转量之差限于 ±1.2°，按旧值 65%、新值 35% 平滑。"
)
para(
    "行程系数取 0.85 倍平滑误差加 0.38 倍剩余角误差均摊值，限于 −0.65 至 1.4。高度系数取上一周期下滑米数乘 4,800，限于 −1 至 2。两项分别乘关节轨迹增量，减少欠转和下沉。"
)
head("如何理解证据")
para(
    "纯反馈每个设置 560 条，学习策略按三个训练种子各测同一批 560 条。转好和转差按同一策略与初态配对。交叉重采样直径和训练种子 10,000 次，保留块内工况。仅 7 个直径、3 个训练种子，区间用于探索，未校正多重比较。"
)
para(
    "四种算法的每个种子都获得正的整体增益。TD3 的补偿区间仍跨零，说明差异对直径组成敏感。"
)
head("开启补偿后，相对纯反馈的增益与 95% 区间（百分点）")
for i, a in enumerate(ALG[1:5]):
    v = S[a]["vs_feedback"]
    lo, hi = v["interval"]
    label(44, y + 12, names[i + 1], 9)
    rect(110, y + 6, 290, 1, "#DFE9EF")
    rect(210, y, 1, 17, gray)
    rect(210 + lo * 105, y + 6, (hi - lo) * 105, 2, teal)
    rect(207 + v["delta"] * 105, y + 4, 6, 6, rust)
    label(410, y + 12, interval(v), 9)
    y += 20
end()
page(
    2,
    "泛化边界出现在棱角和摩擦条件",
    "单元格为开启补偿后的成功次数    /    纯反馈每种外形 70 次，各算法 210 次",
)
table(
    [129, 76, 76, 76, 76, 76],
    [["外形", *names[:5]]]
    + [
        [n, *[S[a]["shape"][i][1] for a in ALG[:5]]]
        for i, n in enumerate(
            [
                "圆柱",
                "正 64 边形",
                "轻椭圆 1%",
                "椭圆 4%",
                "倒圆 90%",
                "倒圆 65%",
                "倒圆 30%",
                "尖角六边形",
            ]
        )
    ],
)
head("两个分母回答不同问题")
para(
    "原五类等权保留圆柱、64 边形、两类椭圆和尖角盖。纯反馈 247/350，PPO 745/1,050，TD3 742/1,050。六角盖占 20%，该组为零时上限 80%。新增三种倒圆后改为八类等权，三类始终为零，给定这三类失败时上限为 62.5%。"
)
para(
    "倒圆比例为圆弧半径与外接半径之比。训练使用 95%、80%、50%，测试使用 90%、65%、30%。TD3 在三种留出倒圆上共 186/630，全部来自 90% 这一档。"
)
head("摩擦分层    /    关闭 → 开启，纯反馈每行 112 次，算法每行 336 次")
table(
    [114, 79, 79, 79, 79, 79],
    [["滑动 / 滚动 mm", *names[:5]]]
    + [
        [n, *[f"{p} → {q}" for a in ALG[:5] for p, q, _ in [S[a]["friction"][i]]]]
        for i, n in enumerate(
            ["1.2 / 2.0", "1.2 / 1.5", "1.1 / 2.0", "1.0 / 2.0", "1.2 / 3.0"]
        )
    ],
)
para(
    "最大增益来自 3 mm 高滚动阻力。1.2 / 2 mm 下四种算法反而均略退步。未训练的奇数直径仍使用标定几何。奇数直径与新倒圆同时留出时，PPO 为 100 → 99，TD3 为 104 → 110，分母均为 360。"
)
end()
page(
    3,
    "六角盖先修抓取，再检验交接",
    "三批独立初态，每批 140 个场景    /    5 + 9 + 9 个设置    /    共 3,220 条轨迹",
)
head("第一批    /    预先评估六种循环顺序")
para(
    "对 60 次预计换指，用接触面法线的对向程度或支撑弦与两侧摩擦锥的夹角余量评分。落指相位 0.932 附近尝试提前内收 0.27 mm。每次抓取只选一次顺序，平面近似未包含重力和完整三维力矩。"
)


def hex_table(rows):
    table(
        [143, 75, 75, 72, 72, 72],
        [["控制方式", "抬升 >2 mm", "≥60°", "最高角", "≥6 N", "成功"]]
        + [
            [n, v["lift"], v["over60"], f"{v['best']:.1f}°", v["peak"], v["hits"]]
            for n, k in rows
            for v in [H[k]]
        ],
    )


hex_table(
    list(
        zip(
            ["原顺序", "法线排序", "摩擦锥排序", "提前落指", "摩擦锥 + 提前落指"],
            ["order_" + k for k in ["base", "normal", "cone", "touch", "cone_touch"]],
        )
    )
)
head("第二、三批    /    沿手指接近方向求边界")
para(
    "支撑函数给出平行切线距离，斜向接近时可能留下空隙。用外接半径乘 cos(30°) 再除以偏离面法线角的余弦，求射线与六边形交点。第二批改变抓取修正比例和内收量。第三批固定精确抓取，改变转动阶段的修正和内收。下表列代表组。"
)
hex_table(
    [
        ("抓取原值", "pick_0_0"),
        ("抓取修正一半", "pick_0.5_0"),
        ("抓取完整修正", "pick_1_0"),
        ("新初态，仅修抓取", "sweep_0_0"),
        ("继续修正 + 0.12 mm", "sweep_1_0.12"),
        ("继续修正 + 0.24 mm", "sweep_1_0.24"),
    ]
)
para(
    "抬升按第 300 步高度测量。最后一组仅 10/140 全程保持双指承力，137/140 触及力上限。即使某次转到约 88°，也不能认为已学会换指。下一步应把释放条件绑定到新支撑指的实测负载和滑移。"
)
end()

page(
    4,
    "关节角误差下降，带载迁移仍失败",
    "MuJoCo → PyBullet    /    固定腕座，16 个活动关节    /    关节指令回放",
)
head("从三指末端代理扩展到多刚体手")
para(
    "按原模型重建各连杆质量、质心、主惯量、关节轴、限位和碰撞凸包。20 个随机关节姿态共检查 320 个坐标系。最大关节锚点距离 2.72×10⁻⁸ m，旋转矩阵差的最大范数 5.94×10⁻⁷。"
)
para(
    "用 8 组阶跃、共 560 步拟合位置和速度增益。先搜索 54 对共享增益，再逐关节尝试六个候选。换独立激励验证，平均关节角 RMSE 由 8.38 降到 7.15 和 7.04 毫弧度。"
)
head("负载验证    /    每行 100 次，力和支撑列均为次数")


def loaded(items, labels):
    table(
        [142, 86, 89, 99, 93],
        [["配置", "通过", "≥6 N", "离台未回落", "保持双指"]]
        + [
            [n, v["hits"], v["peak"], v["clear"], v["support"]]
            for n, v in zip(labels, items)
        ],
    )


loaded(R["loaded"], ["MuJoCo 参考", "Bullet 默认", "共享增益", "逐关节增益"])
head("另取 100 次，固定逐关节增益，调整指体接触刚度")
loaded(data["soft"], ["MuJoCo 参考", "默认接触", "3,000 N/m", "12,000 N/m"])
para(
    "3,000 N/m 时保持双指的次数从 28 增至 62，同时有 93 次达到或超过 6 N。单独放软接触仍未满足联合条件。各失败项可能重叠。"
)
para(
    "源控制器在 MuJoCo 产生指令，Bullet 自行积分，未按 Bullet 接触重新规划。未辨识全部接触参数、驱动摩擦、掌部和自碰撞。该试验只能检验指令迁移，尚不能推断独立闭环迁移或真机效果。"
)
end()
page(
    5,
    "训练方案、验收条件与下一步",
    "原装 ORCA 三指    /    手腕与手臂固定    /    无附加指垫    /    仿真研究",
)
head("等决策预算    /    15 份策略")
para(
    "NVIDIA RTX 3090。每种配置使用种子 11、22、33，各 2,048 次周期决策，合计 30,720 次，完成 1,995 个回合。16 维输入，输出高度、夹持、行程的有界残差。两层各 64 单元，学习率 0.0005，折扣 0.96，批量 64。各算法更新次数、算力与回合长度有差异。"
)
para(
    "训练直径 26、28、30 mm，延迟 0、20、60、100 ms。每 512 次决策调整采样池，从圆形与近圆形逐渐引入更小倒圆，最后加入尖角。随机阶段 PPO 每回合随机选池，样本构成也会改变。补偿开启时课程 PPO 多通过 8/1,680，区间 −0.24 至 +1.37 个百分点。"
)
head("测试范围")
para(
    "直径 25 至 31 mm × 五种摩擦 × 八种外形 × 两个独立初态。位置扰动每轴 ±0.65 mm，定位偏差 ±0.18 mm，延迟 20 ms。外形和初始朝向可用，摩擦由带噪合成特征分类。训练与测试使用不同初态种子。"
)
head("严格通过必须同时满足")
para(
    "完整 4,060 步、步长 2 ms。离台后不回碰，无其他部位接触，转动期净高度超过 2 mm，竖直分量大于 0.97。净转角 360° 至 370°，最大回退小于 1°，每 50 步窗口有正进展。末 0.2 秒峰值角速度低于 0.1 rad/s，线速度低于 3 mm/s。"
)
para(
    "每指有效换位至少 19 次、次序交替，每指正功超过 0.05 mJ，峰值指力小于 6 N。自离台起持续至少两指承力。用逐项记录复算成功标志，主表按有序任务列表还原场景。"
)
head("各训练种子开启补偿后的通过次数    /    每格 560 次")
table(
    [149, 120, 120, 120],
    [["方法", "种子 11", "种子 22", "种子 33"]]
    + [[n, *S[a]["counts"][1]] for n, a in zip(names[1:], ALG[1:])],
)
head("下一轮优先级")
para(
    "先在新初态下验证逐次重规划。第三指达到稳定负载且锥余量为正再释放旧指，接近力上限立即退让。随后以接触冲量、滑移和转矩联合校准两引擎，再独立闭环评估。扩大算法预算前先验证尖角盖能连续跨过两个面。"
)
end()
C.save()
