"""Scripted demonstrator: records episodes through webagent.agent.run without a human.

    python scripts/demonstrate.py TASK_NAME [TASK_NAME ...]

Each TASK_NAME is a tasks/github/<name>.json file with a plan in
scripts/demonstrations.json. The policy at each step: navigate first if the plan
says so, follow navigation clicks, extract every matching item in the current
outline view at once, follow pagination, scroll, then finish. Repository
descriptions come from the GitHub API (`gh api`, authenticated) and are checked
against the page text. Episodes are written to data/episodes/<name>-001.json with
reviewed=false; check them (e.g. against the API) before marking them reviewed.

Plan keys: org (repository lists), nav (true: click the org's Repositories tab
first), filter ["prefix"|"contains", text] on the repository name, limit (first N
in page order), max_pages (1: first page only), goto (URL to navigate to first), release ("owner/repo": first
release page only), release_nav (true: start on the repository page and click its Releases link).

Several names can be recorded in parallel by running more than one process.
"""
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

from webagent.agent import run, save_episode
from webagent.browser import Browser
from webagent.outline import elements

ROOT = Path(__file__).resolve().parent.parent
NEXT = {"next", "next page"}


def api_descriptions(org):
    out = subprocess.check_output(["gh", "api", "--paginate", f"orgs/{org}/repos?per_page=100&type=public",
                                   "--jq", ".[] | {html_url, description}"], text=True)
    return {r["html_url"].lower(): r["description"] for r in map(json.loads, out.splitlines())}


class Oracle:
    def __init__(self, record_type, nav, is_item, max_pages=None, descriptions=None, limit=None, goto=None):
        self.record_type, self.nav, self.is_item = record_type, list(nav), is_item
        self.max_pages, self.descriptions = max_pages, descriptions or {}
        self.limit, self.goto, self.page, self.notes = limit, goto, 1, []

    def set_context(self, observation, domains, records, record_type=None):
        self.obs, self.records = observation, records

    def _links(self):
        lines = self.obs["text"].splitlines()
        for ref, item in elements(self.obs).items():
            line = next(l for l in lines if l.startswith(f"[{ref}] "))
            url = line.rsplit(" ", 1)[-1]
            yield ref, item, url if url.startswith("http") else "", line, lines.index(line), lines

    def predict(self, messages):
        more_below = self.obs["window"] < self.obs["windows"] - 1
        if self.goto:
            url, self.goto = self.goto, None
            return {"type": "navigate", "url": url}
        if self.limit is not None and len(self.records) >= self.limit:
            return {"type": "finish", "status": "complete"}
        if self.nav:
            label, wanted = self.nav[0]
            for ref, item, url, *_ in self._links():
                if wanted(item, url):
                    self.nav.pop(0)
                    return {"type": "click", "target_id": ref}
            if more_below:
                return {"type": "scroll", "direction": "down"}
            raise RuntimeError(f"navigation target not found: {label}")
        collected = {r["url"].rstrip("/") for r in self.records}
        records, seen = [], set()
        for ref, item, url, line, index, lines in self._links():
            if url and url.rstrip("/") not in collected and url not in seen and self.is_item(item, url):
                seen.add(url)
                records.append(self._record(item, url, line, index, lines))
        if self.limit is not None:
            records = records[:self.limit - len(self.records)]
        if records:
            return {"type": "extract", "records": records}
        if self.max_pages is None or self.page < self.max_pages:
            for ref, item, url, *_ in self._links():  # pagination sits below the list
                if item["role"] == "link" and item["name"].strip().lower() in NEXT and not item["disabled"]:
                    self.page += 1
                    return {"type": "click", "target_id": ref}
        if more_below:
            return {"type": "scroll", "direction": "down"}
        return {"type": "finish", "status": "complete"}

    def _record(self, item, url, line, index, lines):
        evidence = line.split("] ", 1)[1]
        name = item["name"]
        if self.record_type == "repository":
            desc = self.descriptions.get(url.lower(), "missing")
            if desc == "missing":
                self.notes.append(f"no API entry for {url}")
                desc = None
            if desc is not None:
                desc = " ".join(desc.split())
                following = lines[index + 1] if index + 1 < len(lines) else ""
                if desc not in following.split(" · "):  # truncated on the page: keep the visible text
                    pieces = following.split(" · ")
                    guess = pieces[1] if len(pieces) > 1 and pieces[0].startswith("Public") else None
                    self.notes.append(f"description differs from API for {name}: page piece {guess!r}")
                    desc = guess if guess and guess in self.obs["text"] else None
            return {"name": name, "url": url, "description": desc, "evidence": evidence}
        if self.record_type == "release":
            return {"tag": unquote(url.rsplit("/releases/tag/", 1)[1]), "title": name, "url": url, "evidence": evidence}
        raise ValueError(self.record_type)


def org_repo(org):
    return lambda item, url: item["role"] == "link" and re.fullmatch(rf"https://github\.com/{org}/[^/?#]+", url, re.I)


def repos_tab(org):
    return ("Repositories tab", lambda item, url: re.fullmatch(rf"https://github\.com/orgs/{org}/repositories", url, re.I))


def named(kind, value):
    value = value.lower()
    test = (lambda n: n.startswith(value)) if kind == "prefix" else (lambda n: value in n)
    return lambda item: test(item["name"].lower())


def oracle(spec):
    if "release" in spec:
        repo = re.escape(spec["release"])
        nav = [("Releases link", lambda item, url: re.fullmatch(rf"https://github\.com/{repo}/releases", url, re.I))]
        return Oracle("release", nav if spec.get("release_nav") else [],
                      lambda i, u: re.search(rf"/{repo}/releases/tag/[^/]+$", u), max_pages=1)
    org = spec["org"]
    is_item = org_repo(org)
    if "filter" in spec:
        base, keep = is_item, named(*spec["filter"])
        is_item = lambda item, url: base(item, url) and keep(item)
    return Oracle("repository", [repos_tab(org)] if spec.get("nav") else [], is_item, limit=spec.get("limit"),
                  goto=spec.get("goto"), max_pages=spec.get("max_pages"), descriptions=api_descriptions(org))


def record(name, plans):
    task = json.loads((ROOT / "tasks/github" / f"{name}.json").read_text())
    policy = oracle(plans[name])
    with Browser(task["domains"]) as browser:
        browser.open(task["start_url"])
        episode = run(browser, policy, task["instruction"], task["domains"], 40, task["group"], task.get("record_type"))
    episode["task_file"] = f"tasks/github/{name}.json"
    episode["recorder"] = "scripted demonstrator (scripts/demonstrate.py); needs review"
    save_episode(episode, ROOT / "data/episodes" / f"{name}-001.json")
    actions = " ".join(s["action"]["type"][0] for s in episode["steps"])
    print(json.dumps({"task": name, "status": episode["status"], "error": episode["error"],
                      "records": len(episode["records"]), "actions": actions, "notes": policy.notes},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    plans = json.loads((ROOT / "scripts/demonstrations.json").read_text())
    for name in sys.argv[1:]:
        try:
            record(name, plans)
        except Exception as exc:
            print(json.dumps({"task": name, "status": "script-error", "error": f"{type(exc).__name__}: {exc}"}), flush=True)
