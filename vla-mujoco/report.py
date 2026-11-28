"""Build the offline experiment report from measured CSVs and run metadata."""
import argparse
from collections import defaultdict
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean, stdev


LABELS = {
    "scripted_teacher": "脚本教师", "no_language": "行为克隆 · 去除指令",
    "mini_vla_k1": "基础 VLA · 每步重算", "mini_vla_k3": "基础 VLA · 执行完整动作块",
    "ppo": "PPO", "ppo_kl": "PPO + KL 早停", "residual_ppo": "参考动作残差 PPO",
    "rl_token": "RL Token 风格残差 PPO", "mars": "MARS 风格阶段路由",
}
TITLES = {"hand": "Aitachi-Hand / ORCA Hand", "bimanual": "OpenArmX 双臂"}


def success(rows):
    return sum(r["success"] == "True" for r in rows)


def pct(rows):
    return f"{100 * success(rows) / len(rows):.1f}%"


def render(project):
    base = Path("results") / project
    config = json.loads((base / "run.json").read_text())
    groups = defaultdict(list)
    with (base / "episodes.csv").open() as file:
        for row in csv.DictReader(file):
            groups[row["method"]].append(row)
    tasks = sorted({r["task"] for rows in groups.values() for r in rows})
    rows_html = []
    for method, items in groups.items():
        id_rows = [r for r in items if r["ood"] == "0"]
        ood_rows = [r for r in items if r["ood"] == "1"]
        by_seed = defaultdict(list)
        for r in items:
            by_seed[r["train_seed"]].append(r)
        std = f"{stdev(100*success(rs)/len(rs) for rs in by_seed.values()):.1f}" if len(by_seed)>1 else "—"
        chart = f'<meter min="0" max="100" value="{100*success(items)/len(items):.2f}"></meter>'
        values = [LABELS[method], chart, pct(items), f"{success(items)}/{len(items)}", pct(id_rows), pct(ood_rows), std]
        values += [pct([r for r in items if r["task"] == task]) for task in tasks]
        values += [f"{mean(float(r['policy_p95_ms']) for r in items):.3f}",
                   f"{max(float(r['peak_depth_mm']) for r in items):.2f}"]
        rows_html.append("<tr>"+"".join(f"<td>{v}</td>" for v in values)+"</tr>")
    headers = ["策略", "成功率", "总计", "成功/试次", "常规", "外推", "种子σ/pp", *tasks, "推理 ms¹", "最深接触 mm²"]
    baseline = pct(groups["mini_vla_k1"])
    highest = max((k for k in groups if k in ("ppo","ppo_kl","residual_ppo","rl_token","mars")), key=lambda k: success(groups[k])/len(groups[k]))
    return f"""
    <section><h2>{TITLES[project]}</h2>
    <p>训练示教 {config['demos']} 条。五种在线方法每个种子 {config['steps']:,} 环境步，训练种子 {config['seeds']}。
    每个评估单元 {config['eval']} 个基础场景 × 2 个指令方向 × 2 档初始偏置。
    基础 VLA 每步重算成功率 {baseline}，本次在线对照中最高为 {LABELS[highest]} 的 {pct(groups[highest])}。</p>
    <div class="scroll"><table><thead><tr>{''.join(f'<th>{h}</th>' for h in headers)}</tr></thead>
    <tbody>{''.join(rows_html)}</tbody></table></div>
    <p><a href="{base}/episodes.csv">逐回合 CSV</a> · <a href="{base}/run.json">配置</a> · <a href="logs/{project}.log">运行日志</a>
    · <a href="{base}/ppo_kl-17.json">KL 诊断示例</a> · <a href="{base}/mini_vla.npz">基础策略权重</a></p>
    </section>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", choices=TITLES, nargs="+", default=list(TITLES))
    p.add_argument("--out", default="实验报告.html")
    args = p.parse_args()
    sections = "".join(map(render, args.project))
    from contact_report import hand_section
    physical=hand_section()
    ros = ""
    if "bimanual" in args.project:
        result = json.loads(Path("logs/ros2.json").read_text())
        ros = f"""<p>OpenArmX 实物可见品牌标识。上游开发方为成都长数机器人有限公司；铭牌版本和工厂待核对。Humble 本机 DDS 回归通过，
        {result['commands']} 条轨迹指令及 {result['feedback']} 条关节反馈，代理任务 {escape(result['task'])}，成功 {result['success']}。
        <a href="logs/ros2.json">ROS 2 记录</a> · <a href="https://github.com/openarmx/openarmx">上游索引</a> ·
        <a href="https://github.com/openarmx/openarmx_description">描述文件</a> · <a href="https://github.com/openarmx/openarmx_ros2">运控与 MoveIt 2</a> ·
        <a href="https://github.com/openarmx/openarmx_vla">算法与 LeRobot</a></p>"""
    orca = '<p>官方 ORCA v2 MJCF 已加载并步进 100 次（0.2 s），包含 17 关节及 17 执行器。<a href="logs/orca-model.json">模型日志</a></p>' if "hand" in args.project else ""
    Path(args.out).write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>具身操作对比实验报告</title>
    <style>body{{font:15px/1.7 system-ui,sans-serif;color:#1c2737;background:#eef2f5;margin:0}}main{{max-width:1240px;margin:auto;padding:36px 26px}}
    h1{{font-size:34px;margin:0;color:#133552}}h2{{font-size:23px;color:#133552}}section{{background:white;border:1px solid #d8e3e7;border-radius:12px;padding:12px 24px 20px;margin:20px 0}}
    table{{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;font-size:13px}}th,td{{padding:8px;border-bottom:1px solid #e1e8ed;white-space:nowrap}}td:first-child,th:first-child{{text-align:left}}thead{{background:#eaf2f7}}.scroll{{overflow:auto}}a{{color:#09637d}}meter{{width:64px}}.lead{{border-left:4px solid #117281;padding-left:14px!important}}</style>
    <main><header><h1>具身操作对比实验</h1><p>MuJoCo · 语言条件策略 · 在线强化学习 · 2026-11-28</p></header>
    {physical}<section class="lead"><h2>缩减夹具实验的验证范围</h2><p>两项目通过被动滑块或铰链建立接触控制代理。成功定义为两阶段都达到位置容差并连续稳定 3 个控制周期。
    滑块容差 0.027 m、铰链容差 0.050 rad。公开 ORCA 模型单独做步进。折页为刚性铰链代理，抽屉为滑块往返代理，
    交接为同一物体的两阶段对位代理。真实杯身抓法、浮空保持、柔性毛巾、厂商 CAN/MoveIt 及真机 Sim-to-Real 均待验收。</p>{orca}{ros}</section>
    {sections}
    <section><h2>模型与协议</h2><ul>
    <li>基础视觉语言动作策略以 RGB 标记栅格、方向指令及执行器反馈为输入，经冻结随机特征和岭回归动作头预测三步动作。
    测试使用方向配对与初始偏置外推。该受控词表策略没有加载 SmolVLA 等预训练权重，阶段与部分 RGB 标记由仿真真值生成。</li>
    <li>PPO 使用 Gaussian 策略、GAE、比率裁剪与 Adam。改进项在均值解析 KL 超阈值时停止余下更新轮数。
    残差基线使用同一冻结动作参考。RL Token 风格方法用线性重构瓶颈压缩冻结 BC 表征并训练 PPO 残差。
    MARS 风格方法在同一瓶颈上，用仿真阶段索引路由不同的 actor/critic 参数。
    这些方法是小规模机制对照。论文完整系统还涉及预训练基础策略、在线算法及路由条件。
    <a href="https://arxiv.org/abs/2604.23073">RL Token 论文</a> · <a href="https://arxiv.org/abs/2611.19324">MARS 论文</a></li>
    <li>方法间使用配对测试种子。代理任务类别由种子采样，类别试次数可能不同。表中的重复试次跨训练种子共享评测条件。
    默认仅三种子，数值只用于描述本次运行。¹ 各回合策略调用 P95 的均值，排除 ROS、相机采集、物理步进。² MuJoCo 接触距离负值的观测最大值，真实碰撞验收需独立进行。</li></ul></section></main></html>""", encoding="utf-8")
    report_path=Path(args.out)
    report_path.write_text("\n".join(line.rstrip() for line in report_path.read_text().splitlines())+"\n")


if __name__ == "__main__":
    main()
