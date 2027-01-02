from pathlib import Path
import markdown, html, base64, re, csv
from playwright.sync_api import sync_playwright
import pymupdf


def md(s):
    r = markdown.markdown(s, extensions=["tables", "fenced_code"])
    return re.sub(
        r'src="(\w+\.png)"',
        lambda m: (
            'src="data:image/png;base64,'
            + base64.b64encode(Path(m[1]).read_bytes()).decode()
            + '"'
        ),
        r,
    )


head = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>A171 · When Does Reinforcement Learning Overpay for Information?</title><style>
*{box-sizing:border-box}body{font:16px/1.65 'Microsoft YaHei',sans-serif;margin:auto;color:#193246;background:#eff4f6;max-width:930px}section{background:white;margin:18px auto;border-top:5px solid #10736b;padding:5%;overflow-wrap:anywhere}small{letter-spacing:1px;font-weight:bold;color:#14746e}h1,h2,h3{line-height:1.23;color:#103e59}h1{font-size:29px}img{max-width:100%}pre{background:#eff5f6;padding:10px;white-space:pre-wrap}a,summary{color:#006d68}summary{padding:12px;cursor:pointer;font-weight:bold}table{border-collapse:collapse;font:14px/1.45 Arial;width:100%}td,th{padding:6px;text-align:left;border-bottom:1px solid #d9e0e6}th{background:#193e55;color:white}tr:nth-child(even){background:#f1f6f6}div{overflow:auto}details table{min-width:650px}details{border-bottom:1px solid #dae4e9}@page{size:A4;margin:15mm 16mm}@media print{body{background:white;font:15px/1.59 Arial}section{break-after:page;padding:12px 0;margin:0}section:last-child{break-after:auto}h1{font-size:30px}table{font-size:13px}ol{font-size:13px;line-height:1.38;padding-left:24px}a{text-decoration:none}}</style>"""
s = "\n\n---\n\n".join(
    Path(f + ".md").read_text(encoding="utf8").strip()
    for f in ["front", "core", "results", "end", "risk/model", "risk/design", "risk/outcome","risk/phase_method","risk/phase/review","risk/deadline_method","risk/deadline/review","risk/volume_method","risk/volume/review","risk/canonical_method","risk/canonical/review","risk/exchange_method","risk/exchange/review","risk/allocation_method","risk/allocation/review","risk/jack_method","risk/jack/review","risk/replica_method","risk/replica/review","risk/antfresh_method","risk/antfresh/review","risk/antmask_method","risk/antmask/review"]
)
Path("supplement.md").write_text(s + "\n", newline="\n", encoding="utf8")
s = "\n\n---\n\n".join(
    Path(f+".md").read_text(encoding="utf-8-sig").strip()
    for f in ("abstract","theory","findings","crossing","boundary","handoff","handoff_results","walker_method","walker_results","antstop_method","antstop_results","panel_method","panel_results","discussion")
)
Path("paper.md").write_text(s + "\n", newline="\n", encoding="utf8")
pages = s.split("\n---\n")
article = "".join(
    f"<section><small>A171　/　DECISION-AWARE CONTROL　　 {i + 1:02}　/　{len(pages)}</small>"
    + md(page)
    + "</section>"
    for i, page in enumerate(pages)
)
report = (
    head
    + "<section>"
    + md(Path("README.md").read_text(encoding="utf8"))
    + "</section><section><h2>逐轮方案、统计和复审</h2>"
)
from io import StringIO
class ReportBuffer(StringIO):
    def __iadd__(self, chunk):
        self.write(chunk)
        return self
output = ReportBuffer()
output.write(report)
report = output
for dataset,label in [("risk/panel","A171.4 · 两批校准与混合尾部风险"),("risk/antstop","A171.3 · Ant 本地校准的收益与费用"),("risk/walker","A171.2 · Walker2d 反事实停止与拒绝权"),("risk/hopper","A171.1 · Hopper 的估计、付费与拒绝"),('risk/innovation', 'A170.11 · 同权限下速度突变与付费收益'), ('risk/observer', 'A170.10 · 记忆观测器和已训练策略'), ('risk/memory', 'A170.9 · 免费历史能否恢复付费速度'), ('risk/domain', 'A170.8 · 分域尾部与混合训练'), ('risk/gravity', 'A170.7 · 冻结策略的重力扰动'), ('risk/guard', 'A170.6 · 限制风险阈值偏移'), ('risk/latency', 'A170.5 · 已知延迟的独立复验'), ('risk/angle', 'A170.4 · 按可观测角度分层'), ('risk/branch', 'A170.3 · 反事实成对分支与曲线学习'), ('risk/split', 'A170.2 · 样本分配的留出测试'), ('risk/crossed', 'A170.1 · 校准和测试双向交叉')] + [("risk/antmask","A169.12 · 接触力输入对齐与测试集复核"),("risk/antfresh","A169.11 · 新训练的 Ant PPO 与接触力消融"),("risk/replica","A169.10 · 控制器配对复验"),("risk/jack","A169.9 · 尾部方差与校准下限"),("risk/allocation","A169.8 · 等预算自适应校准"),("risk/exchange","A169.7 · 临界交换与跨任务负迁移"),("risk/canonical","A169.6 · 跨任务排序与策略去重"),("risk/volume","A169.5 · 购买次数与时机分解"),("risk/deadline","A169.4 · 末步限购边界与控制器留出"),("risk/phase","A169.3 · 等支出测量时机与延迟"),("risk","A169.1 · MuJoCo 速度付费观测"),("risk/pricing","A169.2 · 固定网格和尾部费用")]:
    folder=Path(dataset)
    report+='<details><summary>'+label+'</summary>'
    if dataset=="risk":
        protocols=["plan.md","evaluation.md","review.md"]
    else:
        name=folder.name
        protocols=["second.md" if name=="pricing" else name+".md",name+"/review.md"]
    for file in protocols:
        report+=md((Path("risk")/file).read_text(encoding="utf-8-sig"))
    for file in sorted(folder.glob("*.csv")):
        report+=f'<p><a href="{file.as_posix()}">{file.name}</a></p>'
        if file.stem=='pairs':continue
        report+='<table>'
        for j,line in enumerate(csv.reader(file.open(encoding="utf8"))):
            tag='td' if j else 'th'
            report+='<tr>'
            for value in line:
                try:value=f"{float(value):.6g}"
                except ValueError:pass
                report+=f'<{tag}>'+html.escape(value)+f'</{tag}>'
            report+='</tr>'
        report+='</table>'
    report+='</details>'
for i in range(1, 8):
    folder = Path(f"r{i}")
    report += (
        f"<details><summary>R{i}　查看假设、预算与校正结果</summary>"
        + md(Path(f"plan{i}.md").read_text(encoding="utf8"))
        + "<h3>复审</h3>"
        + md((folder / "review.md").read_text(encoding="utf8"))
    )
    for file in sorted(folder.glob("*.csv")):
        report += f'<p><a href="{file.as_posix()}">{file.name}</a></p>'
        if file.stem == "pairs":
            continue
        report += "<div><table>"
        for j, row in enumerate(csv.reader(file.open())):
            tag = "td" if j else "th"
            report += "<tr>"
            for value in row:
                try:
                    value = str(round(float(value), 6))
                except ValueError:
                    pass
                report += f"<{tag}>" + html.escape(value) + f"</{tag}>"
            report += "</tr>"
        report += "</table></div>"
    report += "</details>"
report += "</section>" + article
report = report.getvalue().replace("<table>", "<div><table>").replace("</table>", "</table></div>")
Path("report.html").write_text(report, encoding="utf8")
with sync_playwright() as w:
    b = w.chromium.launch(channel="msedge")
    pg = b.new_page()
    pg.set_content(head + article)
    pg.pdf(path="paper.pdf", print_background=True, prefer_css_page_size=True)
    pg.goto(Path("report.html").resolve().as_uri())
    assert pg.locator("details").count() == 34
    pg.locator("summary").first.click()
    pg.locator("summary").nth(1).click()
    pg.locator("summary").last.click()
    for width in [390, 1440]:
        pg.set_viewport_size(dict(width=width, height=800))
        assert pg.evaluate("document.documentElement.scrollWidth") <= width
    assert pg.evaluate("Array.from(document.images).every(i=>i.naturalWidth>0)")
    b.close()
d = pymupdf.open("paper.pdf")
print(len(d), [len(z.get_text()) for z in d])
assert len(d) == len(pages) and all(len(z.get_text()) > 500 for z in d)
