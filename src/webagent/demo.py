"""Dependency-free deterministic integration demo; no model quality claim."""
from .agent import run
from .policy import ScriptPolicy

RECORD = {"url": "https://github.com/demo/example", "name": "example", "description": "example public repository",
          "evidence": 'link "example" https://github.com/demo/example'}
EXTRACT = {"type": "extract", "records": [{"ref": "e5", "description": "example public repository"}]}


PAGES = [
    '- main [ref=e1]:\n  - heading "demo" [level=1] [ref=e2]\n'
    '  - link "Repositories" [ref=e3] [cursor=pointer]:\n    - /url: /demo?tab=repositories',
    '- main [ref=e1]:\n  - heading "Repositories" [level=1] [ref=e4]\n'
    '  - link "example" [ref=e5]:\n    - /url: /demo/example\n  - text: example public repository',
]


class FixtureBrowser:
    """Serves raw AI-mode ARIA snapshots like ``browser.Browser.observe``."""
    def __init__(self):
        self.page = 0

    def observe(self):
        return {"url": "https://github.com/demo", "aria": PAGES[self.page], "blocked": False}

    def execute(self, action):
        if action != {"type": "click", "target_id": "e3"}:
            raise ValueError("Unexpected fixture action")
        self.page = 1


def demo():
    return run(FixtureBrowser(), ScriptPolicy([
        {"type": "click", "target_id": "e3"},
        EXTRACT,
        {"type": "finish", "status": "complete"},
    ]), "List all public repositories for demo", ["github.com"], group="demo")
