"""Build a portable Chinese report using only local tables and figures."""

import csv, base64, html
from pathlib import Path
import markdown


def table(file, fields):
    rows = list(csv.DictReader(open(file, encoding="utf8")))

    def fmt(x):
        try:
            return f"{float(x):+.6f}" if abs(float(x)) < 1 else f"{float(x):.5f}"
        except ValueError:
            return x or "—"

    head = "<tr>" + "".join("<th>" + x + "</th>" for x in fields.values()) + "</tr>"
    body = "".join(
        "<tr>"
        + "".join("<td>" + html.escape(fmt(r[k])) + "</td>" for k in fields)
        + "</tr>"
        for r in rows
    )
    return '<div class="table"><table>' + head + body + "</table></div>"


def md(file):
    s = Path(file).read_text(encoding="utf8")
    return (
        markdown.markdown(s, extensions=["tables"])
        .replace("<table>", '<div class="table"><table>')
        .replace("</table>", "</table></div>")
    )


def fig(name):
    return (
        "data:image/png;base64,"
        + base64.b64encode(Path(name + ".png").read_bytes()).decode()
    )


style = """*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#162e40;font:16px/1.85 'Microsoft YaHei',sans-serif}main{max-width:1080px;margin:auto;padding:22px}header,section{background:white;border:1px solid #dae4e7;border-radius:15px;padding:clamp(18px,4vw,44px);margin:18px 0}header{background:#113049;color:white}header b{color:#90e8de}header a{color:white}h1,h2,h3{line-height:1.4;margin:.5em 0}h1{font-size:clamp(25px,4vw,40px)}h2{font-size:24px}h3{margin-top:1.5em}a{color:#08706c;text-underline-offset:4px}img{max-width:100%;height:auto}summary{cursor:pointer;font-weight:700;color:#08706c}.table{overflow-x:auto;margin-bottom:20px}table{border-collapse:collapse;width:100%;font-size:14px;line-height:1.55}td,th{padding:10px;text-align:left;border-bottom:1px solid #dce6ea;font-variant-numeric:tabular-nums}th{background:#dff1ee;white-space:nowrap}tr:nth-child(even){background:#f5f9fa}.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0}.metrics div{padding:15px;background:#21445c;border-radius:9px}.metrics b{font-size:27px;display:block}code{overflow-wrap:anywhere}section{overflow-wrap:anywhere}nav a{margin-right:18px}article{border-left:4px solid #007d72;padding:12px;background:#eff9f7} @media(max-width:620px){main{padding:9px}.metrics{grid-template-columns:1fr}.metrics b{display:inline;margin-right:15px}td{min-width:90px}} @media print{body{background:white;color:black}section,header{border:none;margin:0;padding:4px}header,header b,header a{color:black}tr,img{break-inside:avoid}section{break-before:page}}"""
revision = md("UPDATE.md")
for chart in ["durability", "neural_results", "tuning_panels"]:
    revision = revision.replace('src="' + chart + '.png"', 'src="' + fig(chart) + '"')
revision += (
    "<details><summary>展开补验设计与各轮复审</summary>"
    + md("FOLLOWUP.md")
    + "</details>"
)
doc = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>论文 B · 预测误差与策略收益</title><style>{style}</style><main>
<header><b>强化学习研究　/　论文 B　/　独立实验</b><h1>预测得更准，策略就更好吗？</h1>
<p>单步试跑可以找到更好的更新。但在相同交互预算下，多训练八次的固定基线在全部 24 个种子块上超过早期试跑。</p>
<div class="metrics"><div><b>17,584</b>累计训练路径，含消融</div><div><b>864</b>严格配对更新起点</div><div><b>24</b>主检验种子块</div></div>
<nav><a href="#revision">新增复验</a><a href="#design">方案</a><a href="#primary">确证</a><a href="#cost">成本</a><a href="#limits">原始泛化</a><a href="#review">复审</a><a href="paper.pdf">英文 PDF</a></nav></header>
<section id="revision">{revision}</section>
<section id="design"><h2>原研究 01　先区分四个判断</h2>
<p>第一，普通回归是否在未用于拟合的回合上预测得更准。第二，策略梯度的抽样波动是否更小。第三，把该梯度真正送入 Adam、PPO 裁切或 TRPO 线搜索后，策略是否更好。第四，耗费同样数量的仿真步，选择更新能否提高最终回报。</p>
<article>两动作例子中，动作 1 的概率为 0.1，奖励等于动作。基线从 0.1 改成 0.9，预测风险从 0.09 增至 0.73，梯度方差却从 0.0576 降至 0。按符号更新时两种做法产生完全一样的步长。</article>
<h3>如何隔离基线的贡献</h3><p>128 条完整轨迹分四折，64 条拟合、32 条验证、32 条应用，轮换四次。基础权重取策略对数概率梯度的范数平方。在此解附近，对整条轨迹的梯度残差做带惩罚的最小二乘，得到修正 d。固定组包含普通回归、分数加权、整轨迹和中点。动态组通过验证方差、标准误收缩、跨半批方向和保守否决决定修正量。两组各四选一，按任务和算法分别选型。</p><details><summary>展开原始设计与检验标准</summary>{md("PLAN.md")}</details></section>
<section id="primary"><h2>02　新种子确证</h2><p>动态减固定的均值差 −0.000287，95% 区间跨零。下表每行 24 个种子，末行先按种子对九个组合取平均。各组为每步奖励，摆杆除以 10。区间为逐项区间。</p>"""
fields = {
    "task": "任务",
    "algo": "算法",
    "fixed_mean": "固定",
    "dynamic_mean": "动态",
    "delta": "平均差",
    "lo": "下界",
    "hi": "上界",
    "holm": "Holm p",
}
doc += table("test/summary.csv", fields)
doc += f"""<img alt="九项原始动力学及偏移结果" src="{fig("effects")}"><img alt="三项任务每16次更新的训练曲线" src="{fig("learning")}"><p>小车接近饱和，摆杆 A2C 在调优集领先，确证集转为落后。调优胜者没有按测试成绩重选。</p>
<details><summary>查看冻结选择和偏移后重训</summary>{table("locked.csv", dict(task="任务", algo="算法", fixed="固定", dynamic="动态", tuning_difference="调优集差"))}{table("shift/summary.csv", fields)}</details></section>
<section id="cost"><h2>03　反事实分支与预算代价</h2>
<p>864 个相同起点分别试八种更新。普通回归相比分数加权在 803 个点的预测误差更低，其中回报胜 340，负 437，平 26。设 ±0.0001 观察带，胜 90、负 148、其余 565。横轴负值表示预测误差降低，纵轴负值表示更新收益变差。</p><img alt="三个任务中的失配" src="{fig("mismatch")}">
<p>以新回合选型和独立回合评分，512 次试跑的单步平均优势为 0.000195。每个候选只试 8 次，降至 0.000060。下图左侧为单次更新，右侧为独立训练的最终效应。</p>
<img alt="试跑的单步结果与终局结果" src="{fig("probes")}">
<article>终局差 −0.003434 = 选择本身的差 −0.000737 − 额外八次训练带来的 0.002697。约 79% 的差来自普通训练的机会成本。比较按交互量匹配，未匹配运行时间。</article>"""
for f, h, k in [
    ("decision.csv", "独立分支选型", "rule"),
    ("nested.csv", "同一批数据的试跑次数敏感性", "episodes"),
    ("probes/summary.csv", "试跑与继续训练", "arm"),
    ("lag/summary.csv", "延迟门", "arm"),
    ("horizon/summary.csv", "200 步摆杆原始总回报差", "arm"),
]:
    cols = {k: "候选或次数"}
    if k == "arm":
        cols.update(
            {"reference": "对照"}
            if "probes" in f
            else {"ref": "对照"}
            if "lag" in f
            else {"metric": "策略类型"}
        )
    cols.update(dict(delta="差值", lo="下界", hi="上界", p="原始 p"))
    if "summary" in f:
        cols["holm"] = "Holm p"
    doc += "<h3>" + h + "</h3>" + table(f, cols)
doc += f"""</section><section id="limits"><h2>04　能推广到哪里</h2>
<p>换重力、杆长和质量后重新训练，平均差 −0.000561，95% 区间 [−0.000957, −0.000200]。直接迁移原权重为 −0.000660，区间 [−0.001758, +0.000343]。两种检验不能合并。200 步摆杆使用 24 个全新种子，另以官方 Gymnasium 运行 9,216 个确定性回合。三项随机策略对照经 Holm 校正均未显著。</p>
<p>B1–B9 的证据来自紧凑型线性参数策略、非线性特征、全回报和三个仿真系统。当前支持控制变量失配与选择成本研究。多次独立调参与小型神经网络复验见页首。大型神经网络与离策略算法尚待验证。暂无依据宣称普适提升或期刊分区。</p></section>
<section id="review">{md("REVIEW.md")}<h3>复现与原始数据</h3><p><a href="README.md">复现命令</a>　<a href="paper.md">英文源稿</a>　<a href="fork.csv">分支明细</a>　<a href="probes/results.csv">等预算评估</a>　<a href="test/ablation.csv">消融</a></p><p>图表和正文已嵌入 HTML，可离线阅读。跳转 PDF 和原始数据需保持目录结构。训练路径包含共享随机数，不能等同于独立显著性样本。</p></section></main></html>"""
Path("report.html").write_text(doc, encoding="utf8")
