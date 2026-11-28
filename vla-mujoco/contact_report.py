"""Physical-task sections built from episode logs. No manually entered success rates."""

import csv
from html import escape
from pathlib import Path
from statistics import mean


def read(name):
    with Path(name).open() as f:
        return list(csv.DictReader(f))


def select(rows, **criteria):
    return [r for r in rows if all(r[k] == str(v) for k, v in criteria.items())]


def ratio(rows):
    return f"{sum(int(float(r['success'])) for r in rows)}/{len(rows)}"


def table(head, rows):
    return (
        "<div class='scroll'><table><thead><tr>"
        + "".join(f"<th>{escape(str(h))}</th>" for h in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def link(url, title):
    return f'<a href="{url}">{title}</a>'


def hand_section():
    h = read("results/orca_contact.csv")
    modes = {
        "open": "张手",
        "light": "固定轻握",
        "firm": "固定紧握",
        "feedback": "位移阈值纠偏",
    }
    rows = []
    for method, title in modes.items():
        r = select(h, method=method)
        rows.append(
            [
                title,
                *[ratio(select(r, condition=f)) for f in ("0.0", "0.7", "2.0", "10.0")],
                sum(int(v["triggered"]) for v in select(r, condition="10.0")),
            ]
        )
    knobs = []
    for method in ("joint_feedback", "shooting_mpc"):
        r = select(h, method=method)
        knobs.append(
            [
                method,
                ratio(select(r, condition="-0.28")),
                ratio(select(r, condition="0.28")),
                f"{mean(float(v['angle_error_rad']) for v in r):.3f}",
            ]
        )
    return f"""<section><h2>ORCA Hand · 17 轴接触操作</h2>
    <p>使用官方 v2 右手碰撞网格与关节限位。在可撤去的托架上放置 45 g 圆柱，指令驱动各指屈曲。撤架后要求物体偏离释放位置不超过 25 mm，随后三秒内至少 90% 的物理步有两根不同手指接触。初始位姿按六个种子扰动。沿圆柱轴向施力 130 ms，记录位移及阈值响应。</p>
    {table(["控制器", "无扰动", "0.7 N", "2 N", "10 N", "10 N 触发数"], rows)}
    <p>固定轻握和固定紧握已经覆盖这批扰动。反馈控制从扰动前的稳定位置估计位移，超过 7 mm 后加大屈曲。强扰动时出现失败，已有数据不足以宣称反馈优于固定握持。这里使用仿真物体位姿，实机还需相机或指尖传感器估计滑移。</p>
    <h3>被动旋钮的双向定位</h3><p>目标角 ±0.28 rad。终态误差须小于 0.06 rad 并持续至少 0.25 s，过程中须有手部接触。预测控制在独立仿真状态中前滚八种手指命令，各预测 160 ms，仅把选定的关节目标施加于执行中的手。物体转角由手指接触驱动。</p>
    {table(["控制器", "负角目标", "正角目标", "平均绝对终差 / rad"], knobs)}
    <p>预测控制使用铰链角度和仿真动力学，可用作教师。换成纯 RGB 学生、同杯沿与杯身两种抓法、材料变化及真机复测仍待完成。
    {link("results/orca_contact.csv", "120 条接触评测")} · {link("orca_project/contact_eval.py", "执行与评分代码")}</p></section>"""
