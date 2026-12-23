"""Optional offline UI regression checks. Install Playwright and Chromium or set B1_BROWSER.

Run python src/defects/check_review_browser.py. No production pages or profiles are used.
"""
import base64
import json
import os
from pathlib import Path
import tempfile

from playwright.sync_api import sync_playwright


def fixture(root):
    page = Path(__file__).with_name("review.html").read_text(encoding="utf8")
    (root / "sample.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">'
        '<circle cx="50" cy="50" r="40" fill="#b32243"/></svg>', encoding="utf8")
    votes = base64.b64encode(json.dumps([["健康期", "无"], ["初发期", "有"]]).encode()).decode()
    data = dict(batch="synthetic-browser-test", reviewer="B",
                cases=[dict(id="R-SYNTHETIC", path="sample.svg", votes=votes)])
    html = root / "index.html"
    html.write_text(page.replace("/*DATA*/", json.dumps(data)), encoding="utf8")
    return html.as_uri()


def wait_ready(page):
    page.wait_for_selector("#photo:visible")


def assert_hidden(page):
    assert not page.is_visible("#ref")
    assert not any(page.locator("#ref td").all_text_contents())


def choose(page, first=True):
    if first:
        page.check("#unseen")
    page.locator("#stage label").first.click()
    page.locator("#scratch label").first.click()
    page.fill("#reason", "中心果面无斑点，未见线状浅痕。")


def fail_writes(page):
    page.evaluate("""() => {
      Storage.prototype.setItem = () => {throw new DOMException("quota", "QuotaExceededError")};
    }""")


def paused(page):
    page.wait_for_selector("#notice:visible")
    assert_hidden(page)
    assert not page.is_visible("#entry") and not page.is_visible("#waiting")
    assert page.is_disabled("#submit") and page.is_disabled("#restore")


def saved(page):
    return page.evaluate("JSON.parse(localStorage.getItem(storageKey)).rows[0]")


def reload_page(page):
    page.reload()
    wait_ready(page)


def check_workflow(page):
    choose(page)
    for text in ("\u200b", "1", "无。", "初发期，无", "[AI辅助] 【同伴参考】 １", "健康期／有"):
        page.fill("#reason", text)
        page.click("#lock")
        assert page.is_visible("#feedback") and "first" not in saved(page)
        assert_hidden(page)
    page.fill("#reason", "正常果皮可见。")
    fail_writes(page)
    page.click("#lock")
    paused(page)
    assert "first" not in saved(page)
    # The lock failed before any reference was exposed.
    reload_page(page)
    assert_hidden(page)
    page.click("#lock")
    first = saved(page)["first"]
    assert_hidden(page)
    fail_writes(page)
    page.click("#reveal")
    paused(page)
    assert "revealed_at" not in saved(page)
    reload_page(page)
    assert_hidden(page)
    assert not page.is_visible("#unseen") and saved(page)["first"] == first
    page.click("#reveal")
    assert page.is_visible("#ref")
    reveal = saved(page)["revealed_at"]
    choose(page, first=False)
    page.fill("#reason", "\u200b")
    page.click("#finish")
    assert "final" not in saved(page)
    page.fill("#reason", "中心区域清晰，未见异常。")
    fail_writes(page)
    page.click("#finish")
    paused(page)
    assert "final" not in saved(page)
    reload_page(page)
    assert page.is_visible("#ref") and not page.is_visible("#unseen")
    assert saved(page)["revealed_at"] == reveal
    page.click("#finish")
    with page.expect_download() as result:
        page.click("#submit")
    doc = json.loads(result.value.path().read_bytes())
    assert doc["kind"] == "submission" and doc["rows"] == [saved(page)]
    return doc


def check_reassignment(page):
    page.click("#reassign")
    page.fill("#reassignReason", "\u200b")
    page.click("#confirmReassign")
    assert page.is_visible("#reassignDialog")
    page.fill("#reassignReason", "已见参考")
    fail_writes(page)
    page.click("#confirmReassign")
    paused(page)
    reload_page(page)
    assert_hidden(page)
    assert page.is_visible("#unseen")
    page.click("#reassign")
    page.fill("#reassignReason", "已见参考")
    page.click("#confirmReassign")
    assert saved(page)["seen"] is True
    reload_page(page)
    assert_hidden(page)
    assert not page.is_visible("#unseen")


def check_import(page, doc):
    def restore(record):
        data = dict(doc, rows=[record])
        page.set_input_files("#importFile", dict(name="test.json", mimeType="application/json",
                                                 buffer=json.dumps(data).encode()))

    page.on("dialog", lambda dialog: dialog.accept())
    row = doc["rows"][0]
    restore(dict(row, first=dict(row["first"], reason="\u200b")))
    page.wait_for_selector("#notice:visible")
    assert_hidden(page)
    fail_writes(page)
    restore(row)
    page.wait_for_function("document.getElementById('restore').disabled")
    paused(page)
    reload_page(page)
    assert_hidden(page)
    restore(row)
    page.wait_for_selector("#ref:visible")
    assert saved(page) == row
    # A progress import cannot remove a locked judgment or its disclosure.
    restore(dict(id=row["id"], seen=True, reassign_reason="已见原判", at=row["final"]["at"]))
    page.wait_for_selector("#notice:visible")
    assert saved(page) == row


def check_conflict(page):
    choose(page)
    page.click("#lock")
    page.click("#reveal")
    assert page.is_visible("#ref")
    other = page.context.new_page()
    other.goto(page.url)
    paused(other)
    # Simulate a legacy tab that ignores Web Locks.
    before = saved(page)
    other.evaluate("""() => {
      const doc=JSON.parse(localStorage.getItem(storageKey));
      localStorage.setItem(storageKey, JSON.stringify(doc,null,2));
    }""")
    paused(page)
    other.close()
    reload_page(page)
    assert saved(page) == before and not page.is_visible("#unseen")


def main():
    with tempfile.TemporaryDirectory() as directory, sync_playwright() as pw:
        url = fixture(Path(directory))
        browser = pw.chromium.launch(executable_path=os.environ.get("B1_BROWSER"),
                                     args=["--disable-background-networking", "--disable-component-update",
                                           "--disable-sync", "--disable-extensions"])
        errors = []
        for test in (check_workflow, check_reassignment, check_import, check_conflict):
            ctx = browser.new_context(offline=True)
            ctx.set_default_timeout(4500)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(url)
            wait_ready(page)
            if test == check_workflow:
                doc = test(page)
            elif test == check_import:
                test(page, doc)
            else:
                test(page)
            ctx.close()
            assert not errors, errors
            print(test.__name__, "OK")
        browser.close()


if __name__ == "__main__":
    main()
