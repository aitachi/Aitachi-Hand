from playwright.sync_api import sync_playwright
from pathlib import Path
import tempfile

with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    page = b.new_page(viewport=dict(width=1400, height=960))
    err = []
    page.on("pageerror", lambda e: err.append(str(e)))
    page.goto(Path("report.html").resolve().as_uri())
    print(page.title(), page.locator("section").count(), page.locator("option").count())
    print("overflow", page.evaluate("document.documentElement.scrollWidth"))
    page.screenshot(path=str(Path(tempfile.gettempdir()) / "a155view.png"))
    page.locator("#pick").select_option(label="A154研究/grid.csv")
    assert page.locator("#data tr").count() == 41
    page.locator("#query").fill("sac_tr")
    assert page.locator("#data tr").count() == 6
    with page.expect_download() as d:
        page.locator("#save").click()
    print(d.value.suggested_filename)
    page.set_viewport_size(dict(width=390, height=840))
    print("mobile", page.evaluate("document.documentElement.scrollWidth"))
    print(
        page.evaluate(
            "Array.from(document.images).filter(v=>!v.src.startsWith('data:')).length"
        )
    )
    print(err)
    assert not err
    b.close()
