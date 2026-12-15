"""Generate the three-finger benchmark from measured episodes."""

from cap_audit import ROOT, read
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
import os

pdfmetrics.registerFont(
    TTFont("cn", os.getenv("REPORT_FONT", "C:/Windows/Fonts/simhei.ttf"))
)
c = Canvas(str(ROOT / "report.pdf"), pagesize=(595, 842))
c.setTitle("Aitachi-Hand | 三指翻盖与拧螺丝")
c.setAuthor("Aitachi")
navy = "#122D45"
teal = "#00746A"


def text(y, s, x=38, size=11, color=navy):
    assert x + pdfmetrics.stringWidth(s, "cn", size) < 577, s
    c.setFont("cn", size)
    c.setFillColor(HexColor(color))
    c.drawString(x, y, s)


def header(title, n):
    text(
        795,
        f"AITACHI-HAND      /      ORCA V2     +     MUJOCO 3.17.0                     0{n}",
        color=teal,
    )
    text(744, title, size=21)
    text(
        40,
        "仿真复验    /    2026.12.16         数据    hands-rl/cap_flip/stats.json",
        size=10,
        color=teal,
    )


def lines(y, *strings):
    for j, s in enumerate(strings):
        text(y - 21 * j, s)


def table(y, name):
    for j, a in enumerate(["", "base", "ppo", "sac", "cem"]):
        data = (
            ["控制器", "样本 / 档", "一倍", "两倍", "三倍"]
            if not a
            else [
                "共享控制" if a == "base" else a.upper(),
                str(stats[name]["1"][a]["n"]),
                *[f"{r[a]['pct']:.1f}%" for r in stats[name].values()],
            ]
        )
        if not j:
            c.setFillColor(HexColor("#E4F4F2"))
            c.rect(30, y - 7, 530, 25, fill=1, stroke=0)
        for x, value in zip([38, 160, 275, 378, 480], data):
            text(y - 25 * j, value, x, color=teal if not j else navy)


stats = read(ROOT / "stats.json")
header("三指捏起瓶盖，翻面后再转一圈", 1)
lines(
    702,
    "拇指、食指、中指夹持直径 28 mm 的中空瓶盖。外置五轴腕台负责对位、抬升和旋转。",
    "瓶盖为自由刚体。抬升前须检测到托台支撑和三指夹持，离台后不得回落或借其他部位支撑。",
)
text(630, "01    调整夹持时序后的平面托台结果", size=14, color=teal)
table(591, "flat/tuned")
lines(
    451,
    "位置偏移在水平两轴独立采样，标准差为 1.2、2.4、3.6 mm。另加 0.12 mm 定位噪声。",
    "开发集选出拇指提前 24 ms 合拢、夹持高度上调 0.5 mm。三档复用相同权重和随机种子。",
    "每指从抬升指令开始每 2 ms 承载至少 0.01 N。抬高超过 70 mm，翻面误差不超过 10°。",
    "随后绕瓶盖自身轴净转至少 360°，偏离倒置方向不超过 12°。3 秒内连续停稳至少 100 ms。",
)
text(330, "02    回放与局限", size=14, color=teal)
r = read(ROOT / "flat/tuned/demo.json")["result"]
lines(
    292,
    f"PPO 示例    初态 {r['seed']}，最高抬升 {r['height_mm']:.1f} mm，翻面后旋转 {r['turn']:.2f}°，停稳 {r['stable_ms']} ms。",
    "拇指、食指和中指的最低法向力分别为 "
    + "、".join(f"{v:.2f}" for v in r["low_N"])
    + " N。",
    "细支撑柱在三倍扰动下，三种算法的严格成功率仅为 72% 至 77%。换成托台改变了任务条件。",
    "最终托台使用新初态。取消水平对位后共享控制器三倍扰动成功率为 14%，保留对位为 100%。",
    "基础控制器已能高频完成任务。三种算法均只学习夹紧量和转角修正，尚无稳定优势。",
    "实验未模拟完整机械臂，未验证固定手腕时单靠指腹捻转，也未进行实物测试。",
)
c.showPage()
header("三指旋入已对牙的手拧螺丝", 2)
lines(
    704,
    "螺距 1.5 mm。无电机驱动螺丝，旋转来自三指摩擦，轴向进给由理想螺旋约束确定。",
    "要求三指持续受力，3 秒内顺时针转满一圈，进给 1.50 ± 0.08 mm，并连续停稳 100 ms。",
)
text(634, "01    单次轴心定位", size=14, color=teal)
table(596, "screw")
text(446, "02    固定夹具下平均 16 次独立定位读数", size=14, color=teal)
table(406, "filtered")
r = read(ROOT.parent / "thumb_screw/demo.json")["result"]
lines(
    266,
    "原始单次读数标准差为 0.12、0.24、0.36 mm。平均定位在仿真开始前完成，未计采集时间。",
    f"单次定位 PPO 示例    旋入 {r['turn']:.2f}°，进给 {r['depth_mm']:.3f} mm，最大螺距误差 {r['pitch_error_mm']:.3f} mm。",
    "两组使用不同的 100 个初态。每种算法分别用三个训练种子，300 回合只有 100 个独立初态。",
    "每次训练 128 回合，共 768 次策略决策。PPO、SAC 学习状态反馈，CEM 搜索固定残差。",
    "本实验未包含找孔、起牙、错牙、锁紧扭矩或螺纹材料变形。定位噪声未包含系统偏差。",
)
c.save()
