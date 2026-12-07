"""Playwright adapter returning raw ARIA snapshots; IDs are Playwright aria refs."""
from .contracts import allowed_url


class Browser:
    def __init__(self, domains, headed=False):
        self.domains, self.headed = domains, headed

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
        # Read-only: nothing that could change state leaves the browser, whatever the model clicks.
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            self.blocked_writes = getattr(self, "blocked_writes", 0) + 1
            route.abort()
        # Every document navigation (including redirects/iframes) is scoped.
        elif request.is_navigation_request() and not allowed_url(request.url, self.domains):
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
        """Raw snapshot; ``outline.render`` turns it into the model observation."""
        # Client-rendered lists (GitHub's repository pages) keep loading after
        # domcontentloaded; observing too early shows an empty list and the model
        # rightly finishes. Demonstrations were recorded with the same settle.
        try:
            self.page.wait_for_load_state("networkidle", timeout=8000)
        except Exception:  # long-polling pages never go idle; observe anyway
            pass
        self.page.wait_for_timeout(1200)
        if not allowed_url(self.page.url, self.domains):
            raise ValueError("Page escaped allowed domains")
        # Password fields never reach the model, the episode, or a target ref.
        self.page.evaluate("""() => document.querySelectorAll('input[type=password]')
            .forEach(e => e.setAttribute('aria-hidden', 'true'))""")
        aria = self.page.aria_snapshot(mode="ai")
        text = self.page.locator("body").inner_text()[:18000].lower()
        blocked = getattr(self, "http_status", None) in (401, 403, 429) or any(
            phrase in text for phrase in ("verify you are human", "access denied", "rate limit exceeded"))
        return {"url": self.page.url, "aria": aria, "blocked": blocked}

    def _target(self, target_id):
        target = self.page.locator(f"aria-ref={target_id}")
        if target.count() != 1:
            raise ValueError("Unknown or stale element ID")
        return target

    def execute(self, action):
        kind = action["type"]
        if kind == "navigate":
            self.open(action["url"])
        elif kind == "click":
            target = self._target(action["target_id"])
            href = target.evaluate("e => e.href || null")
            if href and not allowed_url(href, self.domains):
                raise ValueError("Link outside allowed domains")
            target.click()
            self.page.wait_for_load_state("domcontentloaded")
        elif kind == "fill":
            target = self._target(action["target_id"])
            target.fill(action["text"])
            if action["submit"]:
                target.press("Enter")
                self.page.wait_for_load_state("domcontentloaded")
        elif kind == "scroll":
            self.page.mouse.wheel(0, 700 if action["direction"] == "down" else -700)
        if kind in ("click", "fill", "scroll"):
            self.page.wait_for_timeout(300)
