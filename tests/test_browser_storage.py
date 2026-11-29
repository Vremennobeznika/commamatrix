from __future__ import annotations

import os
from pathlib import Path
from urllib.parse import urlparse

import pytest


def test_sign_in_without_persistent_storage():
    playwright = pytest.importorskip("playwright.sync_api")
    ui = Path(__file__).parents[1] / "src/commamatrix/builtin/http_connector/ui"
    with playwright.sync_playwright() as driver:
        browser = driver.chromium.launch(channel=os.getenv("PLAYWRIGHT_CHANNEL"))
        page = browser.new_page()
        page.set_default_timeout(5000)
        page.add_init_script("""Object.defineProperty(window, "localStorage", {
            get() { throw new DOMException("Storage blocked", "SecurityError") }
        })""")

        def serve(route):
            url = urlparse(route.request.url)
            if url.hostname != "ui.test":
                return route.abort()
            name = url.path.removeprefix("/commamatrix/ui/").strip("/") or "index.html"
            if name in {"index.html", "app.js", "styles.css", "logo.svg"}:
                return route.fulfill(path=ui / name)
            if name == "commamatrix/api/login":
                return route.fulfill(json={"access_token": "test"})
            if name == "commamatrix/api/me":
                assert route.request.headers.get("authorization") == "Bearer test"
                return route.fulfill(json={"username": "reader", "id": 1})
            return route.fulfill(json={})

        page.route("**/*", serve)
        page.goto("http://ui.test/commamatrix/ui/")
        page.set_viewport_size({"width": 320, "height": 568})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.set_viewport_size({"width": 1280, "height": 720})
        page.locator("#auth-username").fill("reader")
        page.locator("#auth-password").fill("example")
        page.locator("#auth-submit").click()
        playwright.expect(page.locator("#user-label")).to_have_text("reader")
        page.locator("#logout-btn").click()
        playwright.expect(page.locator("#auth-form")).to_be_visible()
        browser.close()
