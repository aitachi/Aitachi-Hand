from pathlib import Path
import markdown, csv, html
from playwright.sync_api import sync_playwright

pages = Path("paper.md").read_text(encoding="utf8").split("\n---\n")


def md(s):
    return markdown.markdown(s, extensions=["tables", "fenced_code"])


body = "".join(
    f"<section><small>AITACHI  /  A158  　 · 　 SIMULATION STUDIES　　 {i:02} / {len(pages):02}</small>{md(s)}</section>"
    for i, s in enumerate(pages, 1)
)
css = """*{box-sizing:border-box}body{margin:auto;max-width:900px;background:#eef3f5;color:#182e40;font:16px/1.62 'Microsoft YaHei',sans-serif}section{background:white;padding:5%;margin:18px auto;border-top:5px solid #00766d}h1,h2{line-height:1.25;color:#113d57}h1{font-size:30px}h3,small,a{color:#00766d}small{font-weight:bold;letter-spacing:1px}table{border-collapse:collapse;font:14px/1.6 Consolas,monospace;width:100%}td,th{padding:5px;text-align:right;border-bottom:1px solid #dae3e7}td:first-child,th:first-child{text-align:left}th{background:#163e56;color:white}tr:nth-child(even){background:#f2f7f9}blockquote{border-left:4px solid #00a58a;padding:10px;margin:0;background:#effaf7}blockquote p{margin:0}pre,code{white-space:pre-wrap;overflow-wrap:anywhere}pre{padding:12px;background:#eff5f7}div{overflow:auto}a{overflow-wrap:anywhere}@page{size:A4;margin:15mm 16mm}@media print{body{background:white;font-size:14px}section{padding:10px 0;margin:0;break-after:page}section:last-child{break-after:auto}table{font-size:13px}h1{font-size:27px}}"""
head = (
    '<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>A158 · 动作后悔值与迁移风险</title><style>'
    + css
    + "</style>"
)
extra = ""
for file in [
    "review.csv",
    "results.csv",
    "replica.csv",
    "attribute.csv",
    "reach_summary.csv",
    "fetch.csv",
    "motors.csv",
    "deep_summary.csv",
    "held_summary.csv",
    "transfer.csv",
    "held.csv",
]:
    rows = list(csv.reader(open(file, encoding="utf8")))

    def cell(x):
        try:
            return str(round(float(x), 5))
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
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge")
    pg = b.new_page()
    pg.set_content(head + body)
    pg.pdf(path="paper.pdf", print_background=True, prefer_css_page_size=True)
    page = (
        head
        + "<section>"
        + md(Path("README.md").read_text(encoding="utf8"))
        + "</section>"
        + body
        + extra
    )
    page = page.replace("<table>", "<div><table>").replace("</table>", "</table></div>")
    Path("report.html").write_text(page, encoding="utf8")
    pg.set_content(page)
    for width in [390, 1440]:
        pg.set_viewport_size(dict(width=width, height=800))
        assert pg.evaluate("document.documentElement.scrollWidth") <= width
    b.close()
