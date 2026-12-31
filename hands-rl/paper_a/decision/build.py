import re, base64, json
from pathlib import Path
import markdown, csv, html
from playwright.sync_api import sync_playwright


def md(s):
    return markdown.markdown(s, extensions=["tables", "fenced_code"])


css = """summary{cursor:pointer;padding:12px;color:#165769;font-weight:bold}details{border-bottom:1px solid #cadae2}img{max-width:100%}*{box-sizing:border-box}body{margin:auto;max-width:900px;background:#eef3f5;color:#182e40;font:16px/1.62 'Microsoft YaHei',sans-serif}section{background:white;padding:5%;margin:18px auto;border-top:5px solid #00766d}h1,h2{line-height:1.25;color:#113d57}h1{font-size:30px}h3,small,a{color:#00766d}small{font-weight:bold;letter-spacing:1px}table{border-collapse:collapse;font:14px/1.6 Consolas,monospace;width:100%}td,th{padding:5px;text-align:right;border-bottom:1px solid #dae3e7}td:first-child,th:first-child{text-align:left}th{background:#163e56;color:white}tr:nth-child(even){background:#f2f7f9}blockquote{border-left:4px solid #00a58a;padding:10px;margin:0;background:#effaf7}blockquote p{margin:0}pre,code{white-space:pre-wrap;overflow-wrap:anywhere}pre{padding:12px;background:#eff5f7}div{overflow:auto}a,p,li{overflow-wrap:anywhere}@page{size:A4;margin:15mm 16mm}@media print{body{background:white;font-size:14px}section:has(img){line-height:1.44}section{padding:10px 0;margin:0;break-after:page}section:last-child{break-after:auto}table{font-size:13px}h1{font-size:27px}}"""
head = (
    '<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>A160–167 · 价值估计与控制决策</title><style>'
    + css
    + "</style>"
)


def doc(file, tag):
    pages = Path(file).read_text(encoding="utf8").split("\n---\n")
    v = "".join(
        f"<section><small>A160–167　/　{tag}　　 {j:02} / {len(pages):02}</small>"
        + md(page)
        + "</section>"
        for j, page in enumerate(pages, 1)
    )
    return re.sub(
        r'src="([a-zA-Z0-9_]+.png)"',
        lambda m: (
            'src="data:image/png;base64,'
            + base64.b64encode(Path(m[1]).read_bytes()).decode()
            + '"'
        ),
        v,
    )


def table(path):
    rows = list(csv.reader(open(path, encoding="utf8")))

    def fmt(v):
        try:
            return str(round(float(v), 7))
        except ValueError:
            return html.escape(v)

    return (
        "<table>"
        + "".join(
            "<tr>" + "".join(f"<{k}>" + fmt(v) + f"</{k}>" for v in row) + "</tr>"
            for j, row in enumerate(rows)
            for k in ["td" if j else "th"]
        )
        + "</table>"
    )


page = head + doc("README.md", "中文实验报告")
extra = doc("prior_sac/README.md","A167 · SAC 先验").replace('href="../paperB.pdf"', 'href="paperB.pdf"')
extra = re.sub(r'href="(plan.md|tests.csv|pairs.csv|cells.csv)"',r'href="prior_sac/\1"',extra)
extra = extra.replace('src="../priorfees.png"','src="data:image/png;base64,'+base64.b64encode(Path('priorfees.png').read_bytes()).decode()+'"')
page += extra
for key in ["tests","cells","pairs"]:
    page += '<section><h2>A167 · '+key+'</h2>'+table('prior_sac/'+key+'.csv')+'</section>'
page += doc("factorial/README.md","A166 · SAC 消融").replace('href="../paperB.pdf"', 'href="paperB.pdf"')
page = re.sub(r'href="(plan.md|tests.csv|paired.csv|cells.csv|effects.csv|rule.csv)"',r'href="factorial/\1"',page)
for key in ["tests","effects","cells","rule"]:
    page += '<section><h2>A166 · '+key+'</h2>'+table('factorial/'+key+'.csv')+'</section>'
for key,label in [('results','主检验和区间'),('diagnostic','强基线和补充对照'),('regimes','逐工况绝对值'),('rounds','逐轮训练、统计与复审')]:
    page += '<section><h2>A165 · '+label+'</h2>'+table('joint/'+key+'.csv')+'</section>'
page += "<section><h2>A160 · 历史 20 轮独立复审</h2>"
ledger = [
    json.loads(s) for s in Path("ledger.jsonl").read_text(encoding="utf8").splitlines()
]
assert [z["round"] for z in ledger] == list(range(1, 21))
with open("review.csv", "w", encoding="utf8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["round", "plan", "outcome", "review", "utc"])
    for z in ledger:
        i = z["round"]
        name = f"r{i:02}"
        plan = (
            "Full budget paired critic test"
            if i == 1
            else json.loads(Path(name + ".json").read_text(encoding="utf8"))["reason"]
        )
        w.writerow([i, plan, z["outcome"], z["review"], z["time"]])
        page += (
            f"<details><summary>{name}　"
            + html.escape(z["review"])
            + "</summary><p>"
            + html.escape(plan + " / " + z["outcome"])
            + "</p>"
            + table(name + "_stats.csv")
            + "</details>"
        )
page += "</section>"

page += re.sub(r'href="([\w.-]+)"', r'href="supplement/\1"', doc("supplement/README.md","补充实验"))
for key,title in [('primary','等预算主检验'),('tasks','逐任务对照'),('delay','延迟压力测试'),('lag_tests','到达时刻预测'),('stress','尺度偏移'),('gate','校准门控')]:
    page += '<section><h2>'+title+'</h2>'+table('supplement/'+key+'.csv')+'</section>'
with open('supplement/files.csv', encoding='utf8') as stream:
    records = [[r['repo'],r['revision'],r['file']] for r in csv.DictReader(stream)]
page += """<section><h2>历史文件检索</h2><label>仓库或路径 <input id="search" type="search" placeholder="例如 decision/r20.json"></label>
<p id="total"></p><ol id="hits"></ol></section><script>const records=""" + json.dumps(records,ensure_ascii=False).replace('<',r'\u003c') + """;
const query=document.getElementById('search'), hits=document.getElementById('hits');
function render(){
 const term=query.value.trim().toLowerCase();
 const matches=records.filter(([repo,rev,file])=>(repo+'/'+file).toLowerCase().includes(term));
 document.getElementById('total').textContent=matches.length+' / '+records.length+' 项，最多显示前 50 项。点击在线查看固定版本。';
 hits.replaceChildren();
 for(const [repo,rev,file] of matches.slice(0,50)){
  const row=document.createElement('li'),link=document.createElement('a');
  link.href='https://github.com/aitachi/'+repo+'/blob/'+rev+'/'+file.split('/').map(encodeURIComponent).join('/');
  link.textContent=repo+'/'+file;row.append(link);hits.append(row);
 }
}
query.addEventListener('input',render);render();</script>"""

with sync_playwright() as p:
    browser = p.chromium.launch(channel="msedge")
    pg = browser.new_page()
    for key in "BAC":
        content = doc("paper" + key + ".md", "PAPER " + key + "　 /　 SIMULATION")
        pg.set_content(head + content)
        pg.pdf(
            path="paper" + key + ".pdf",
            print_background=True,
            prefer_css_page_size=True,
        )
        page += '<article id="' + key + '">' + content + "</article>"
    page += "<section><h2>深度训练记录</h2>" + table("r01.csv") + "</section>"
    page = page.replace("<table>", "<div><table>").replace("</table>", "</table></div>")
    Path("report.html").write_text(page, encoding="utf8")
    pg.set_content(page)
    assert pg.locator("details").count() == 20
    pg.locator("details").last.locator("summary").click()
    for width in [390, 1440]:
        pg.set_viewport_size(dict(width=width, height=800))
        assert pg.evaluate("document.documentElement.scrollWidth") <= width
    assert pg.evaluate("Array.from(document.images).every(i=>i.naturalWidth>0)")
    pg.fill('#search','decision/r20.json')
    assert pg.locator('#hits a').count()==1
    browser.close()
import pymupdf

for key in "ABC":
    d = pymupdf.open("paper" + key + ".pdf")
    print(key, len(d), [len(p.get_text()) for p in d])
    assert len(d) == len(
        Path("paper" + key + ".md").read_text(encoding="utf8").split("\n---\n")
    )
    assert all(len(p.get_text()) > 450 for p in d)
