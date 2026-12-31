"""Playwright adapter returning raw ARIA snapshots; IDs are Playwright aria refs."""
import os
from pathlib import Path

from .contracts import allowed_url

# Signed-in sessions (cookies) stay on this machine, outside the repository, readable by the user only.
DEFAULT_SESSION = Path.home() / ".config" / "webagent" / "github-session.json"


class Browser:
    """``session``: a Playwright storage-state file written by ``webagent login``; the agent then reads
    pages as that user (still read-only: every non-GET request is aborted)."""

    def __init__(self, domains, headed=False, session=None):
        self.domains, self.headed, self.session = domains, headed, session

    def __enter__(self):
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(headless=not self.headed)
        state = str(self.session) if self.session and Path(self.session).exists() else None
        if self.session and not state:
            raise ValueError(f"No saved session at {self.session}: run `webagent login` first")
        self.context = self.browser.new_context(service_workers="block", storage_state=state)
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

    def login(self, url, path, done=input):
        """Let a person sign in (headed browser), then save the session to ``path`` (mode 600)."""
        if not self.headed:
            raise ValueError("Signing in needs a visible browser")
        # The person drives the sign-in form (POST, 2FA, passkeys, SSO elsewhere); the model is not
        # running. The route comes off entirely: sync Playwright only runs route handlers while Python
        # is inside a Playwright call, so with it on, every request hung while ``done`` waited for Enter.
        self.context.unroute("**/*", self._route)
        try:
            self.page.goto(url, wait_until="domcontentloaded")
            done("Sign in in the browser window, then press Enter here: ")
        finally:
            self.context.route("**/*", self._route)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.close(fd)
        self.context.storage_state(path=str(path))
        os.chmod(path, 0o600)
        return path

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
        # A click can start its navigation late (GitHub's client-side router), while the page is being read.
        for _ in range(2):
            try:
                return self._observe()
            except Exception as error:
                if "Execution context was destroyed" not in str(error):
                    raise
        return self._observe()

    def _observe(self):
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
            if target.evaluate("e => (e.type || '').toLowerCase() === 'password'"):
                raise ValueError("The agent never types into password fields")  # aria-hidden does not hide them
            target.fill(action["text"])
            if action["submit"]:
                target.press("Enter")
                self.page.wait_for_load_state("domcontentloaded")
        elif kind == "scroll":
            self.page.mouse.wheel(0, 700 if action["direction"] == "down" else -700)
        if kind in ("click", "fill", "scroll"):
            self.page.wait_for_timeout(300)
