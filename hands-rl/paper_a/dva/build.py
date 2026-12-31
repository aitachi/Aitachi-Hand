from pathlib import Path
import markdown, csv, html
from playwright.sync_api import sync_playwright

pages = Path("paper.md").read_text(encoding="utf8").split("\n---\n")


def md(s):
    return markdown.markdown(s, extensions=["tables", "fenced_code"])


body = "".join(
    f"<section><small>AITACHI  /  A159  　 · 　 SIMULATION STUDIES　　 {i:02} / {len(pages):02}</small>{md(s)}</section>"
    for i, s in enumerate(pages, 1)
)
css = """img{max-width:100%}*{box-sizing:border-box}body{margin:auto;max-width:900px;background:#eef3f5;color:#182e40;font:16px/1.62 'Microsoft YaHei',sans-serif}section{background:white;padding:5%;margin:18px auto;border-top:5px solid #00766d}h1,h2{line-height:1.25;color:#113d57}h1{font-size:30px}h3,small,a{color:#00766d}small{font-weight:bold;letter-spacing:1px}table{border-collapse:collapse;font:14px/1.6 Consolas,monospace;width:100%}td,th{padding:5px;text-align:right;border-bottom:1px solid #dae3e7}td:first-child,th:first-child{text-align:left}th{background:#163e56;color:white}tr:nth-child(even){background:#f2f7f9}blockquote{border-left:4px solid #00a58a;padding:10px;margin:0;background:#effaf7}blockquote p{margin:0}pre,code{white-space:pre-wrap;overflow-wrap:anywhere}pre{padding:12px;background:#eff5f7}div{overflow:auto}a{overflow-wrap:anywhere}@page{size:A4;margin:15mm 16mm}@media print{body{background:white;font-size:14px}section{padding:10px 0;margin:0;break-after:page}section:last-child{break-after:auto}table{font-size:13px}h1{font-size:27px}}"""
head = (
    '<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>A159 · DVA-RL 实验与历史证据</title><style>'
    + css
    + "</style>"
)
extra = ""
for file in [
    "audit05/tests.csv",
    "audit05/summary.csv",
    "audit04/tests.csv",
    "audit04/summary.csv",
    "audit03/tests.csv",
    "audit03/matrix.csv",
    "audit02/tests.csv",
    "audit02/summary.csv",
    "audit01/tests.csv",
    "review.csv",
    "results.csv",
    "effects.csv",
    "deep_summary.csv",
    "hopper.csv",
    "fetch_summary.csv",
    "timing_summary.csv",
    "motors.csv",
    "deep_cells.csv",
]:
    rows = list(csv.reader(open(file, encoding="utf8")))

    def cell(x):
        try:
            return x if len(x) == 4 and set(x) <= set("01") else str(round(float(x), 7))
        except ValueError:
            return html.escape(x)

    extra += (
        "<section><h2>"
        + file
        + "</h2><div><table>"
        + "".join(
            "<tr>" + "".join(f"<{k}>{cell(x)}</{k}>" for x in r) + "</tr>"
            for i, r in enumerate(rows)
            for k in ["td" if i else "th"]
        )
        + "</table></div></section>"
    )
import base64, json


def embed(text):
    for name in ("interaction.png", "timing.png", "paired.png"):
        text = text.replace(
            'src="' + name + '"',
            'src="data:image/png;base64,'
            + base64.b64encode(Path(name).read_bytes()).decode()
            + '"',
        )
    return text


body = embed(body)
archive = json.dumps(
    list(csv.DictReader(open("history.csv", encoding="utf8"))), ensure_ascii=False
).replace("<", r"\u003c")
ledger = (
    """<section><h2>历史文件检索</h2><input type="search" id="search" placeholder="按路径、后缀、仓库搜索"><p id="count"></p><ol id="hits"></ol></section><script>
const docs="""
    + archive
    + """;
const search=document.querySelector('#search');
function show(){
let found=docs.filter(d=>(d.repo+'/'+d.path).toLowerCase().includes(search.value.toLowerCase()));
document.querySelector('#count').textContent=found.length+' 条匹配，展示前 50 条，链接指向固定版本';
let hits=document.querySelector('#hits');hits.replaceChildren();
for(const d of found.slice(0,50)){
let a=document.createElement('a');a.textContent=d.repo+'/'+d.path;
a.href='https://github.com/aitachi/'+d.repo+'/blob/'+d.revision+'/'+d.path.split('/').map(encodeURIComponent).join('/');
let li=document.createElement('li');li.append(a);hits.append(li);
}}
search.oninput=show;show();</script>"""
)
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    pg = b.new_page()
    pg.set_content(head + body)
    pg.pdf(path="paper.pdf", print_background=True, prefer_css_page_size=True)
    page = (
        head
        + "<section>"
        + embed(md(Path("README.md").read_text(encoding="utf8")))
        + "</section><section>"
        + md(Path("history.md").read_text(encoding="utf8"))
        + "</section>"
        + ledger
        + body
        + extra
    )
    page = page.replace("<table>", "<div><table>").replace("</table>", "</table></div>")
    Path("report.html").write_text(page, encoding="utf8")
    pg.set_content(page)
    for width in [390, 1440]:
        pg.set_viewport_size(dict(width=width, height=800))
        assert pg.evaluate("document.documentElement.scrollWidth") <= width
    assert pg.locator("#count").inner_text().startswith("7215")
    pg.fill("#search", "regret/README.md")
    assert pg.locator("#hits a").count() > 0
    assert pg.evaluate("Array.from(document.images).every(i=>i.naturalWidth>0)")
    b.close()
