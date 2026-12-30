"""Standalone Chinese report. Local CSV viewer, Markdown archives and inline figures."""

from pathlib import Path
from html import escape as esc
from base64 import b64encode
from bs4 import BeautifulSoup
from urllib.parse import quote
import json, csv, markdown, os, re, hashlib

now = Path.cwd()
os.chdir("../substitute")
D = Path.cwd()
base = D.parent
root = "https://github.com/aitachi/Aitachi-Hand/blob/main/hands-rl/paper_a/"
names = [
    "基线与等预算",
    "动态测量",
    "序贯决策",
    "接触与突变",
    "条件风险",
    "二次测量",
    "长延迟",
    "次数与时机",
    "反馈归因",
    "A154研究",
]
folders = [base] + [
    base / x
    for x in "dynamic sequential contact_value bound recheck triage frontier paired substitute".split()
]


def img(f):
    return "data:image/png;base64," + b64encode(f.read_bytes()).decode()


def rows(f):
    return list(csv.DictReader(open(f + ".csv", encoding="utf-8-sig")))


def table(head, body):
    return (
        '<div class="scroll"><table><thead><tr>'
        + "".join("<th>" + esc(str(x)) + "</th>" for x in head)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + esc(str(x)) + "</td>" for x in row) + "</tr>"
            for row in body
        )
        + "</tbody></table></div>"
    )


def doc(f):
    html = BeautifulSoup(
        markdown.markdown(
            f.read_text(encoding="utf-8-sig"),
            extensions=["tables", "fenced_code", "sane_lists"],
        ),
        "html.parser",
    )
    for x in html.find_all(["script", "iframe", "style", "object"]):
        x.decompose()
    for x in html.find_all("img"):
        p = (f.parent / x.get("src", "")).resolve()
        if p.is_file() and p.suffix == ".png" and p.is_relative_to(base.resolve()):
            x["src"] = img(p)
            x["loading"] = "lazy"
        else:
            x.replace_with(x.get("alt", ""))
    for x in html.find_all("a", href=True):
        if not x["href"].startswith(("https://", "http://", "#")):
            prefix = "" if f.parent == base else f.parent.name + "/"
            x["href"] = root + prefix + x["href"]
        x["target"] = "_blank"
        x["rel"] = "noopener"
    for x in html.find_all("table"):
        x.wrap(html.new_tag("div", attrs={"class": "scroll"}))
    return str(html)


def details(title, s):
    return "<details><summary>" + esc(title) + "</summary>" + s + "</details>"


def rollups():
    parts = []
    for k, (folder, name) in enumerate(zip(folders, names)):
        h = []
        for f in sorted(
            folder.glob("*.md"), key=lambda p: (p.name != "README.md", p.name)
        ):
            h.append(details(f.name, doc(f)))
        parts.append(details(f"{145 + k:03d}　{name}　·　{len(h)} 份文档", "".join(h)))
    return "".join(parts)


csvdata = {}
for src in sorted(now.glob("*.csv")):
    csvdata["A155/" + src.name] = list(csv.reader(open(src, encoding="utf8")))
for folder, name in zip(folders, names):
    for f in sorted(folder.glob("*.csv")):
        key = name + "/" + f.name
        data = list(csv.reader(open(f, encoding="utf-8-sig")))
        if len(data) > 1:
            csvdata[key] = data
for f in (Path("runs/orca.jsonl"), Path("../paired/runs/hand.jsonl")):
    records = list(map(json.loads, open(f)))
    csvdata["手部逐例/" + f.name] = [list(records[0])] + [
        list(x.values()) for x in records
    ]


def section(i, title, body):
    return '<section id="' + i + '"><h2>' + title + "</h2>" + body + "</section>"


def num(x):
    return f"{float(x):+.4f}"


def interval(v):
    return "[" + num(v["lo"]) + ", " + num(v["hi"]) + "]"


head = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>强化学习仿真研究 · 论文 A 全程复盘</title><style>
*{box-sizing:border-box}body{margin:0;color:#19354a;background:#edf2f4;font:16px/1.78 system-ui,"Microsoft YaHei",sans-serif}main,header div,nav div{max-width:1140px;margin:auto;padding:0 24px}header{background:#102e42;color:white;padding:46px 0 38px}header small{letter-spacing:3px;color:#83daca}header h1{font-size:clamp(28px,4vw,44px);line-height:1.25;margin:14px 0}header p{max-width:800px;color:#d2e6ec}nav{position:sticky;top:0;z-index:3;background:#fff;box-shadow:0 1px 7px #17384a18}nav div{display:flex;gap:22px;overflow:auto;white-space:nowrap;padding-block:13px}a{color:#00736d;text-underline-offset:4px}nav a{text-decoration:none;font-weight:650}section{scroll-margin-top:72px;padding:24px 30px;margin:24px 0;background:white;border-radius:14px}h2{margin:0 0 14px;line-height:1.4}h3,summary,strong{color:#00675f}summary{cursor:pointer;padding:12px 2px;font-weight:650}details{border-top:1px solid #dde8ed}details[open]{padding:0 12px 12px}details details{background:#f8fbfc;padding:0 12px}img{display:block;max-width:100%;max-height:890px;margin:20px auto}pre,code{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}pre,blockquote,.note{background:#ecf5f5;padding:14px;border-left:4px solid #088276;margin:14px 0}.scroll{overflow-x:auto;max-height:730px}table{border-collapse:collapse;font-size:14px;min-width:100%;font-variant-numeric:tabular-nums}td,th{text-align:left;padding:9px 12px;border-bottom:1px solid #e1e9ed;white-space:nowrap}th{position:sticky;top:0;background:#19465c;color:white}tr:nth-child(even){background:#eff5f6}details td{white-space:normal;min-width:90px}select,input,button{font:inherit;max-width:100%;border:1px solid #b6ccd2;border-radius:6px;padding:6px 10px;margin:4px;background:white;color:#16535a}button{cursor:pointer}button:hover{background:#d8efeb}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:12px}.stats div{padding:16px;background:#ecf5f5;border-radius:8px}.stats b{display:block;font-size:28px;color:#00675f}p,li{overflow-wrap:anywhere}.warning{background:#fff4df;border-left:4px solid #ba771e;padding:12px}#data td{max-width:470px;white-space:normal;overflow-wrap:anywhere}#data{max-height:480px}small{color:#547182}@media(max-width:650px){main,header div{padding:0 10px}section{padding:16px}details[open]{padding:0 3px}td,th{padding:6px}}@media print{nav,button,input,select{display:none}section{break-inside:auto;padding:4px}.scroll{overflow:visible;max-height:none}td,th{white-space:normal;font-size:9px;padding:3px}body{background:white}}
</style><header><div><small>AITACHI　/　SIMULATION RESEARCH　·　A145 – A155</small><h1>什么让强化学习在仿真中表现更好？</h1><p>论文 A 全程研究汇报　｜　信息替代、价值函数拟合与风险控制<br>按实验版本追踪方法、失败、修订与证据。页面内的正文、图表和数据浏览器可离线使用。</p></div></header><nav><div><a href="#latest">最新复验</a>"""
links = [
    ("result", "A154 判断"),
    ("path", "研究沿革"),
    ("method", "方法与公式"),
    ("training", "20 轮复审"),
    ("solvers", "价值基线"),
    ("sense", "测量与风险"),
    ("native", "25 × 5 矩阵"),
    ("remote", "迁移与泛化"),
    ("failure", "失败与边界"),
    ("archive", "原文档案"),
    ("evidence", "数据浏览器"),
]
head += (
    "".join(f'<a href="#{k}">{name}</a>' for k, name in links) + "</div></nav><main>"
)
out = []


def add(s):
    k, title = links[len(out)]
    out.append(section(k, str(len(out) + 1).zfill(2) + "　" + title, s))


add("""<div class="stats"><div><b>24 / 24</b>相对岭回归评分更高</div><div><b>+0.219</b>终端评分差 · 百分制</div><div><b>−0.0035</b>相对固定权重的评分差</div><div><b>125</b>原生矩阵单元格</div></div>
<p><strong>论文 A 的问题</strong>　在有限观测和相同动作权限下，智能体如何决定何时测量，如何从状态变化中提取可替代的信息，又如何把更好的价值估计转化为策略收益？本轮把三个问题拆开验证。</p>
<p>在三个紧凑动力学模型和三个底层算法上，调整特征、正则、加权与系数的组合优于普通岭回归。固定使用增强拟合的表现相当，去掉不确定性扣减还略好。当前数据不足以将收益归因于自适应决策。跨任务变体和标准环境的结果见第八节。</p>
<p class="warning">完整预算的 15 个任务与算法组合中，7 个提高、5 个持平、3 个下降。等权平均 +1.56 个百分点，但 Walker 上 PPO 下降 14.58 个百分点，A2C 和 TRPO 各下降 2.60 个百分点。每格只有 3 个种子。<br>风险边界　动力学偏移后，经验筛选仍使成功率平均下降 0.0255 个百分点。六角盖正式补测没有成功，按需复测尚未来得及触发。早期实验出现的成功案例不能外推到这一工况。</p>
<p>证据等级按预设主对照、探索性消融、单种子覆盖和历史记录划分。本文只评价仿真研究，尚未经同行评审。每张表的分母和基线依所在实验定义。只有“主对照”采用两项 Holm 校正。</p>""")
history = [
    ["145", "同预算选择", "测哪些回合与测多少次分开，检查动作权限、标定开销及负迁移。"],
    ["146", "两阶段价值", "比较第一次与第二次购买，区分重用已有轨迹和独立重训。"],
    ["147", "序贯分配", "定位选对回合却买得太少的现象，考察延迟与预算。"],
    ["148", "接触与突变", "净收益可能与任务成功方向相反，接触后跳测代价易被低估。"],
    ["149", "条件风险上界", "按条件限制跳测，仍需处理 PPO 与 A2C 成功率下降。"],
    ["150", "二次主动测量", "即时到达有改善，延迟和六角盖失效仍在。"],
    ["151", "长延迟筛查", "联合通过 3/40 组，按概率回退并报告尾部风险。"],
    ["152", "时机与次数", "通过 13/40，SAC 的正向结果部分迁移至 TD3。"],
    [
        "153",
        "反馈归因",
        "同流复核 13→21 组，换检验新增 0 组。精确梯度相对单采样 +0.0084 分，区间跨零。",
    ],
    ["154", "底层求解器", "前瞻主对照与外部迁移分开。固定增强基线仍是有力对手。"],
]
add(
    table(["研究批次", "问题", "证据与遗留问题"], history)
    + """<p>批次编号用于索引。历史各批次共享过任务、模型或数据，不能把通过组数直接串成一条独立的算法学习曲线。第十节可展开每个阶段原有的方法、协议、复审、表格和论文。第十一节可检索逐表数据。</p><p>原始 Reinforcement-Learning-Policy 仓库历史有 408 条训练汇总和 30 条适配汇总。旧 SAC-TR 的高斯 KL 方向与实现有误，旧行仅用于追溯。本轮重新执行采用 a4c9d3c，详见<a href="https://github.com/aitachi/Reinforcement-Learning-Policy/blob/a4c9d3c/control/SAC_TR.md">纠错记录</a>。</p>"""
)
add("""<h3>A1　信息可替代性</h3><p>第 16 步可早测，第 20 步可补测。当前策略限制总购买数最多一次。四步速度增量、接触载荷与控制命令构成残差。先用回归预测晚测与纯反馈的收益差，再把晚测选择的机会成本纳入早测比较。评估时只使用当时可得的特征和已知延迟。</p>
<pre>r = [(v′−v)/0.08 + 0.4v + 0.7x + L]/3 − u
B = clip(q + 0.75·mean(r18,r19) + 0.25·mean(r16,r17), −0.4, 0.4)
F = Y + 0.2 S     U = Y − 0.01 N
晚测条件　预测 F晚 − F跳 &gt; 0.01 且到达时仍可行动
早测条件　预测 F早 − F继续 + 0.01·N继续 &gt; 0.01</pre>
<h3>A2　自适应价值基线</h3><p>每批按完整轨迹分为两折。基础预测使用普通岭回归，增强预测使用状态交互、时间和对数策略梯度平方范数加权。在另一折估计增强方向 d，依据验证误差给出插值系数。随后在整批重拟合，形成策略梯度基线。当前折间估计用于调节系数，最终预测仍使用本批数据，不能据此声称梯度无偏。</p>
<pre>β = (XᵀWX + λI)⁻¹ XᵀWG
uᵢ = meanₜ [wᵢₜ (Gᵢₜ − b₀ᵢₜ) dᵢₜ]
α = clip((mean(u) − κ·sd(u)/√B) / (mean(w d²)+10⁻⁷), 0, 1.2)
Â = G − b₀ − α(b₁−b₀)</pre>
<p>该式对应一维加权残差二次目标加线性保守项的解。限制只作用于基线混合，不等价于策略安全保证。PPO 保留比率裁切，TRPO 保留经验 Fisher、回溯和 KL 限制，A2C 保留一次策略更新。</p>
<h3>A3　经验风险筛选</h3><pre>Y = exp[−(x² + 0.18v²)/0.06]     S = 1{x² + 0.18v² &lt; 0.04}
D = max(Y早测反馈 − Y候选, 0)
接受条件　ΔU &gt; 0，ΔS ≥ 0，额外付费读数减少，最差 2% 的 D 均值 ≤ 0.15</pre><p>本轮按算法和延迟用独立校准样本执行经验筛选，不通过则使用固定早测并保持反馈。上一版的同时统计保证不能直接套用到新策略、新分组和新分布。</p>""")
dev = []
for i in range(1, 21):
    z = json.load(open(f"runs/r{i}.json"))
    dev.append([i, *[num(v[0]) for v in z["rows"]], num(z["rank"][0]), str(z["c"])])
add(
    "<p>每轮重新采样、独立拟合，写出结果并复审后才开始下一轮。开发阶段每种算法覆盖 4 个对象、每个对象 4 个批内重复、48 次更新。按三种算法的最小平均增益优先排序。第 16 轮入选，第 20 轮同配置复验暴露 TRPO 的不稳定。</p>"
    + table(["轮次", "PPO", "A2C", "TRPO", "最弱项", "变更参数"], dev)
    + details("查看全部逐轮结论与下一轮决策", doc(D / "reviews.md"))
)
add(
    "<p>24 个独立随机种子，3 个电机算法，3 个目标动力学。每种方案共 216 个拟合。开发集与验证集使用不同动力学，但目标任务在历史研究中出现过。表中差值为自适应方案减去对应对照的终端评分。</p>"
    + table(
        ["对照", "变化", "95% 区间", "胜出种子", "双侧符号翻转 p", "Holm"],
        [
            [
                r["comparator"],
                num(r["mean"]),
                interval(r),
                r["wins"],
                format(float(r["p"]), ".4g"),
                r["holm"] or "探索",
            ]
            for r in rows("contrast")
            if r["family"] == "all" and r["metric"] == "score"
        ],
    )
    + f'<img alt="学习曲线与对照" src="{img(D / "curves.png")}">'
    + details(
        "拆开正则、特征、加权和固定插值",
        table(
            ["处理", "相对岭回归增益", "区间"],
            [
                [r["arm"], num(r["mean"]), interval(r)]
                for r in rows("factor")
                if r["family"] == "all"
            ],
        ),
    )
    + "<p>pure 完全复现普通岭回归，replay 完全复现冻结策略。low 只降低正则，weighted 再加影响权重，rich 加入增强特征并降低正则，weighted_base 在原正则下加权。各项增益存在交互，不宜简单相加。</p>"
)
sense = []
for k in ("0", "1"):
    for p in ["adaptive", "filtered", "skip", "plain", "late"]:
        r = {
            v["metric"]: v
            for v in rows("sensing")
            if v["delay"] == "-4" and v["shift"] == k and v["policy"] == p
        }
        sense.append(
            [
                "原分布" if k == "0" else "偏移",
                p,
                *[
                    num(r[m]["mean"])
                    for m in ["net", "success", "save", "harm", "tail"]
                ],
                interval(r["success"]),
            ]
        )
add(
    "<p>参照为固定早测并融合反馈。adaptive 联合选择，filtered 加经验筛选，skip 全程跳测，plain 沿用同一调度但剥离融合，late 固定晚测。评分、尾损乘 100，成功率与新增失败报百分点，节省报百分比。偏移把质量乘 1.25、阻尼乘 0.65、先导噪声标准差从 0.18 提至 0.26。</p>"
    + table(
        [
            "条件",
            "策略",
            "净收益",
            "成功变化",
            "节省",
            "新增失败",
            "尾损",
            "成功变化区间",
        ],
        sense,
    )
)
add(
    "<p>官方机器人控制代码的 17 个主算法、2 个裁切敏感性设置和 6 条共享检查点分支。单种子 154，稠密奖励，五个环境共 125 个单元。前 95 个主网格和敏感性实验合计 55,593,350 次交互。三种离策略方法每个向量步更新 1 次，原配置 16 次。图中不能用于判定算法排名或替代多种子验证。</p>"
    + f'<img alt="原生机器人算法矩阵" src="{img(D / "grid.png")}">'
)
add(
    "<h3>神经网络控制器补测</h3><p>每项 20 个种子、65,536 步，原生 GAE 对比在 GAE 上加入时间特征与残差插值。策略网络与原价值网络保持原有训练目标。这是规则迁移，未直接复用四参数电机。表内成功率差值乘 100。</p>"
    + table(
        ["环境", "算法", "原成功率", "变体成功率", "变化（百分点）", "胜出种子"],
        [
            [
                r["env"],
                r["algo"],
                f"{float(r['base']):.2%}",
                f"{float(r['adaptive']):.2%}",
                num(100 * float(r["mean"])),
                r["wins"],
            ]
            for r in rows("neural")
            if r["metric"] == "success"
        ],
    )
    + "<h3>Gymnasium 与 MuJoCo</h3><p>12 个标准任务各 20 个独立种子。采用线性策略、8 代反向配对参数扰动搜索，每代 4 对，每段至多 96 步。测试加入 10% 丢失率和标准差 0.035 的噪声。按预测动作变化和观测年龄触发读取，相对每步读取比较回报。每个种子和条件只有三个评估起点。数值保留任务自身奖励单位，禁止跨行相加。提前终止也会减少测量。</p>"
    + table(
        ["任务", "延迟", "原生回报差", "95% 区间", "平均读数", "平均步数"],
        [
            [
                r["task"],
                r["lag"],
                num(r["mean"]),
                interval(r),
                round(float(r["orders"]), 1),
                round(float(r["horizon"]), 1),
            ]
            for r in rows("gym")
            if r["mode"] == "adaptive"
        ],
    )
)
add("""<h3>ORCA 六角盖是独立失效诊断</h3><p>A153 的 108 个配对分支均未完成 360° 并停稳，增加切向行程反而提前失去支撑。本次对比几何反馈与按需复测，在 3 个历史策略种子、6 种材质、2 个初态下各 36 次。两组均 0/36，平均旋转 14.00°，最佳 36.13°，各 7 次峰值达到或超过 6 N。最多调用控制器 2 次，第 7 次回调才允许的复测从未触发。这是触发时机失效，不能推断补测没有价值。两个批次控制器和初态不同。</p>
<h3>仍缺少哪些证据</h3><ul><li>核心算法的改进尚不能单独归于自适应系数。固定权重和未扣减不确定性的版本是必要强基线。</li><li>主实验与神经迁移采用不同价值表示。尚无一个统一模型在全部算法和所有任务的同等完整预算下完成多种子验证。</li><li>标准环境是短预算探针。接触信息、初始标定、仿真分支和计算仍有成本。未完成全部摩擦、执行器偏置方向和长延迟的全因子交叉。</li><li>论文范围限于仿真。没有真实硬件或独立实验室复现，当前结果不足以保证 SCI 分区和录用。</li></ul>
<p>优先复验固定增强基线与真正自适应门控的差异，在独立任务上按最小有用效应确定样本量。根据预先定义的风险预算重新设计分布偏移下的拒绝机制。将六角盖的补测点移至抓取和首次换指之前。</p>""")
add(
    "<p>下列原文按批次保存。历史文档中的“当前”“后续”等措辞仅对应当时版本。展开查看协议、论文、开发记录和复验。数据与图表内嵌，源代码、外部引文和原始二进制文件通过联网链接访问。</p>"
    + rollups()
)
add(f"""<p>内嵌 {len(csvdata)} 张数据表，共 {sum(len(v) - 1 for v in csvdata.values()):,} 行。选表后可按任意字段过滤或下载当前结果。早期 SAC-TR 旧行仅供追溯。最新代码和原始训练轨迹见<a href="{root}substitute/README.md">公开归档</a>。</p>
<select aria-label="数据表" id="pick"></select><input id="query" placeholder="筛选任意字段"><button id="save">下载筛选 CSV</button><p class="warning" hidden id="old">旧 SAC-TR 仅供追溯，禁止用于校正后的比较。</p><div class="scroll" id="data"></div><button id="back">上一页</button><span id="count"></span><button id="forward">下一页</button><p><small>采集与统计使用本机及三台授权计算节点。主协议 63c23fe，冻结版本 e3eee2a。历史文件按归档目录收录，原始权重、二进制张量和逐步轨迹不在此 HTML 内重复封装。</small></p>""")
out[5] = out[5].replace(
    "</section>",
    "<h3>独立风险审计</h3><p>在看到第一批结果后，固定未筛选的调度器，追加 14,155,776 个独立起点。按 3 算法 × 4 延迟 × 2 分布建立 24 组，在每组同时约束成功、费用、净收益及尾损。采用有界变量的二元相对熵反演界，216 项的总错误预算 0.05。净收益下界为正的有 23 组，成功率差下界达标 0 组。未通过不能直接推断造成伤害。</p>"
    + table(
        ["偏移", "延迟", "算法", "成功差下界", "收益下界", "尾损上界", "启用"],
        [
            [
                r["shift"],
                r["delay"],
                r["algorithm"],
                num(r["success_lower"]),
                num(r["net_lower"]),
                num(r["tail_upper"]),
                r["accept"],
            ]
            for r in rows("certificate")
        ],
    )
    + "</section>",
)
out[7] = out[7].replace(
    "<h3>Gymnasium",
    "<h3>原生完整交互预算再训练</h3><p>每格 3 个新种子，90 次训练。预算依任务为 40 万至 80 万步。两组共享种子，样本量过小，不据此排名。</p>"
    + table(
        ["任务", "算法", "原成功率", "变化百分点", "名义区间（比例）"],
        [
            [
                r["env"],
                r["algo"],
                f"{float(r['base']):.2%}",
                num(100 * float(r["mean"])),
                interval(r),
            ]
            for r in rows("longer")
            if r["metric"] == "success"
        ],
    )
    + "<h3>Gymnasium",
)
out[7] = out[7].replace(
    "</section>",
    details(
        "动力学与执行器偏置的分项压力测试",
        "<p>9 个标准 MuJoCo 任务 × 20 个已训练种子。每个条件每种子一个配对起点，报告按需减每步读取的原生回报差。逐项改摩擦、质量、阻尼、正负动作偏置。此处未重新训练或同步缩放惯量。</p>"
        + table(
            ["任务", "单项条件", "回报差", "名义区间", "胜出种子"],
            [
                [r["task"], r["condition"], num(r["mean"]), interval(r), r["wins"]]
                for r in rows("stress_new")
            ],
        ),
    )
    + "</section>",
)
latest = section(
    "latest",
    "A155　固定增强拟合能否被超过？",
    doc(now / "README.md")
    + details("全部 20 轮独立训练和复审", doc(now / "reviews.md"))
    + details("英文论文与公式", doc(now / "paper.md"))
    + details("预先确定的比较", doc(now / "protocol.md") + doc(now / "additional.md")),
)
out.insert(
    0,
    latest
    + "<section><h2>下方为 A145–A154 历史档案</h2><p>以下“本轮”与“当前”均指各自实验版本。最新复验与历史结果采用不同种子、算法及评估方案。末尾的数据浏览器合并收录本次与历史数据。</p></section>",
)
js = """</main><script>
const db=DATA, el=id=>document.getElementById(id), pick=el('pick'),input=el('query');
let pg=0, now=[],cols=[];
for(const k of Object.keys(db)){pick.add(new Option(k,k))}
pick.value="A155/native_stats.csv";
function show(){let [h,...a]=db[pick.value];cols=h;el('old').hidden=!pick.value.endsWith('history_grid.csv');now=a.filter(r=>r.join(' ').toLowerCase().includes(input.value.toLowerCase()));let t=document.createElement('table');
for(let [i,row] of [h,...now.slice(pg*40,pg*40+40)].entries()){let tr=t.insertRow();for(let cell of row){let v=document.createElement(i?'td':'th');v.textContent=String(cell);tr.appendChild(v)}}
el('data').replaceChildren(t);el('data').scrollTop=0;el('count').textContent=' 共 '+now.length+' 行 · 第 '+(pg+1)+' 页 ';el('back').disabled=!pg;el('forward').disabled=(pg+1)*40>=now.length}
pick.onchange=()=>{input.value='';pg=0;show()};input.oninput=()=>{pg=0;show()};el('back').onclick=()=>{pg--;show()};el('forward').onclick=()=>{pg++;show()};
el('save').onclick=()=>{let s=[cols,...now].map(r=>r.map(x=>'"'+String(x).replaceAll('"','""')+'"').join(',')).join('\\r\\n');let a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\\uFEFF'+s],{type:'text/csv'}));a.download=pick.value.split('/').pop();a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)};show();
</script></html>"""
(now / "report.html").write_text(
    head
    + "".join(out)
    + js.replace(
        "DATA", json.dumps(csvdata, ensure_ascii=False).replace("<", "\\u003c"), 1
    ),
    encoding="utf8",
)
print(
    len(csvdata),
    sum(len(v) - 1 for v in csvdata.values()),
    (now / "report.html").stat().st_size,
)
