"""Dependency-free deterministic integration demo; no model quality claim."""
from .agent import run
from .policy import ScriptPolicy

RECORD = {"name": "example", "url": "https://github.com/demo/example", "description": None, "evidence": "example public repository"}


class FixtureBrowser:
    def __init__(self):
        self.page = 0

    def observe(self):
        return {"snapshot_id": str(self.page), "url": "https://github.com/demo",
                "text": "Repositories" if self.page == 0 else "example public repository",
                "elements": [{"id": "0:repositories", "kind": "a", "text": "Repositories", "href": "?tab=repositories"}] if self.page == 0 else [],
                "blocked": False}

    def execute(self, action):
        if action != {"type": "click", "target_id": "0:repositories"}:
            raise ValueError("Unexpected fixture action")
        self.page = 1


def demo():
    return run(FixtureBrowser(), ScriptPolicy([
        {"type": "click", "target_id": "0:repositories"},
        {"type": "extract", "records": [RECORD]},
        {"type": "finish", "status": "complete"},
    ]), "List all public repositories for demo", ["github.com"], group="demo")
