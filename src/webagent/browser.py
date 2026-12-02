"""Playwright adapter; IDs belong to one observation only."""
import uuid
from .contracts import allowed_url


class Browser:
    def __init__(self, domains, headed=False):
        self.domains, self.headed = domains, headed
        self.targets = {}

    def __enter__(self):
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(headless=not self.headed)
        self.context = self.browser.new_context(service_workers="block")
        self.context.route("**/*", self._route)
        self.page = self.context.new_page()
        self.page.on("response", self._response)
        self.page.set_default_timeout(15000)
        self.page.on("dialog", lambda dialog: dialog.dismiss())
        return self

    def _response(self, response):
        if response.request.is_navigation_request() and response.frame == self.page.main_frame:
            self.http_status = response.status

    def _route(self, route):
        request = route.request
        # Every document navigation (including redirects/iframes) is scoped.
        if request.is_navigation_request() and not allowed_url(request.url, self.domains):
            route.abort()
        else:
            route.continue_()

    def __exit__(self, *exc):
        self.browser.close()
        self.pw.stop()

    def open(self, url):
        if not allowed_url(url, self.domains):
            raise ValueError("URL outside allowed domains")
        response = self.page.goto(url, wait_until="domcontentloaded")
        self.http_status = response.status if response else None

    def observe(self):
        if not allowed_url(self.page.url, self.domains):
            raise ValueError("Page escaped allowed domains")
        snapshot = uuid.uuid4().hex[:12]
        self.targets = {}
        elements = []
        locator = self.page.locator("a[href], button, input:not([type=password]), textarea, [role=button]")
        for index in range(min(locator.count(), 500)):
            element = locator.nth(index)
            if not element.is_visible():
                continue
            kind = element.evaluate("e => e.tagName.toLowerCase()")
            identifier = f"{snapshot}:{index}"
            self.targets[identifier] = element
            elements.append({"id": identifier, "kind": kind,
                             "text": (element.get_attribute("aria-label") or element.inner_text() or element.get_attribute("placeholder") or "")[:200],
                             "href": element.get_attribute("href")})
        text = self.page.locator("body").inner_text()[:18000]
        blocked = getattr(self, "http_status", None) in (401, 403, 429) or any(
            phrase in text.lower() for phrase in ("verify you are human", "access denied", "rate limit exceeded"))
        return {"snapshot_id": snapshot, "url": self.page.url, "text": text,
                "elements": elements, "blocked": blocked}

    def execute(self, action):
        kind = action["type"]
        if kind == "navigate":
            self.open(action["url"])
        elif kind == "click":
            target = self.targets[action["target_id"]]
            href = target.evaluate("e => e.href || null")
            if href and not allowed_url(href, self.domains):
                raise ValueError("Link outside allowed domains")
            target.click()
            self.page.wait_for_load_state("domcontentloaded")
        elif kind == "fill":
            self.targets[action["target_id"]].fill(action["text"])
        elif kind == "scroll":
            self.page.mouse.wheel(0, 700 if action["direction"] == "down" else -700)
        if kind in ("click", "fill", "scroll"):
            self.page.wait_for_timeout(300)
