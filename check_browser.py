"""Run the static inspection replay on two viewport sizes in headless Chromium."""
import csv
import json
import re
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


DOCS = Path(__file__).resolve().parent / "docs"
CASES = json.loads((DOCS / "cases.json").read_text(encoding="utf-8"))
LABELS = ["Pastry", "Z scratch", "K scratch", "Stains", "Dirtiness", "Bumps", "Other faults"]


class StaticFiles(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".mjs": "text/javascript"}

    def log_message(self, *args):
        pass


def check_width(page):
    width, total = page.evaluate("[innerWidth, document.documentElement.scrollWidth]")
    assert total <= width, f"{page.url} spans {total}px on a {width}px screen"


def check_queue(page):
    loc = page.locator
    expect(loc("#queue")).to_be_visible()
    expect(loc("#items .case").first).to_be_visible()
    check_width(page)

    summary = loc("#summary")
    initial = summary.text_content()
    loc("#study summary").click()
    expect(loc(".splits span")).to_have_count(40)
    expect(loc("#comparison")).to_contain_text("More in 8 splits")
    expect(loc("#comparison")).to_contain_text("Fewer in 15")
    check_width(page)
    budget = loc("#budget")
    budget.press("Home")
    expect(budget).to_have_value("0")
    expect(loc("#comparison")).to_contain_text("Tied in 20")
    expect(summary).not_to_have_text(initial)
    expect(loc("#items .case")).to_have_count(0)
    budget.press("End")
    expect(budget).to_have_value(str(len(CASES)))
    expect(summary).not_to_have_text(initial)
    loc("#reset").click()
    expect(budget).to_have_value("78")
    expect(summary).to_have_text(initial)
    expect(loc("#comparison")).to_contain_text("Fewer in 9")
    loc("#study summary").click()

    policy = loc("#policy")
    for strategy in ("margin", "entropy"):
        previous = policy.text_content()
        loc("#strategy").select_option(strategy)
        expect(policy).not_to_have_text(previous)
    for group, count in (("fixed", 43), ("lost", 27)):
        loc("#filter").select_option(group)
        expect(loc("#resultcount")).to_have_text(f"{count} cases")
        expect(loc("#detail")).to_contain_text("Linear baseline chose")
        check_width(page)
    for group in ("missed", "all"):
        previous = loc("#resultcount").text_content()
        loc("#filter").select_option(group)
        expect(loc("#resultcount")).not_to_have_text(previous)
    first_page = loc("#items").text_content()
    loc("#next").click()
    expect(loc("#items")).not_to_have_text(first_page)
    loc("#prev").click()
    expect(loc("#items")).to_have_text(first_page)
    buttons = loc("#items .case")
    buttons.first.click()
    previous = loc("#detail").text_content()
    buttons.nth(1).click()
    expect(loc("#detail")).not_to_have_text(previous)

    with page.expect_download() as event:
        loc("#download").click()
    download = event.value
    assert download.suggested_filename.endswith(".csv")
    with download.path().open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert sorted(int(r["source_row"]) for r in rows) == sorted(c["id"] for c in CASES)
    assert [r["review"] for r in rows] == ["true"] * 78 + ["false"] * (len(CASES) - 78)
    entropy = [float(r["entropy_bits"]) for r in rows]
    assert entropy == sorted(entropy, reverse=True)
    check_width(page)


def check_matrix(page):
    page.locator('nav a[href="#errors"]').click()
    expect(page.locator("#errors")).to_be_visible()
    expect(page.locator("#queue")).to_be_hidden()
    cells = page.locator("#matrix .cell:enabled")
    cells.first.click()
    detail = page.locator("#mapdetail")
    first = detail.text_content()
    cells.last.click()
    expect(detail).not_to_have_text(first)
    for region in ("review", "left"):
        previous = page.locator("#matrix").text_content()
        page.locator("#region").select_option(region)
        expect(page.locator("#matrix")).not_to_have_text(previous)
        check_width(page)


def check_model(page):
    page.locator('nav a[href="#model"]').click()
    expect(page.locator("#model")).to_be_visible()
    expect(page.locator("#errors")).to_be_hidden()
    field, output = page.locator("#input"), page.locator("#prediction")
    field.fill("42, 50")
    page.locator("#score").click()
    expect(output).to_contain_text("27")
    sample = CASES[0]
    field.fill(", ".join(map(str, sample["x"])))
    page.locator("#score").click()
    label = LABELS[sample["p"].index(max(sample["p"]))]
    expect(output.locator("h3")).to_contain_text(re.compile(re.escape(label), re.IGNORECASE))
    expect(output.locator("h3")).to_contain_text(f"{max(sample['p']):.1%}")
    check_width(page)


def smoke(browser, url, width):
    page = browser.new_page(viewport={"width": width, "height": 900}, accept_downloads=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("response", lambda r: errors.append(f"{r.status} {r.url}") if r.status >= 400 else None)
    page.goto(url)
    check_queue(page)
    check_matrix(page)
    check_model(page)
    assert not errors, errors
    page.close()
    print(f"Chromium {width}px passed queue, CSV, matrix and scoring checks")


def main():
    handler = partial(StaticFiles, directory=DOCS)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch()
                for width in (390, 1440):
                    smoke(browser, f"http://127.0.0.1:{server.server_port}/", width)
                browser.close()
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    main()
