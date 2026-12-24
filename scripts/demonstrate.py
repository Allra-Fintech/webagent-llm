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

Generic plans instead give ``steps`` (and ``record_type``; ``org`` for repository descriptions).
Each step is resolved against the current outline, scrolling down until its target shows:
  {"op": "navigate", "url": URL}
  {"op": "click", "target": T}                      T: {"url": regex (full match), "name": regex
  {"op": "fill", "target": T, "text": s, "submit": b}    (search, case-insensitive), "role": role}
  {"op": "extract", "target": T, "limit": n, "pages": n, "state": s}   every match, through windows
                                                    and up to ``pages`` result pages (default 1)
  {"op": "walk", "url": blob URL}                   click down folders (GitHub joins single-child ones)
  {"op": "finish", "status": s, "answer": text, "evidence": [texts the page must show],
   "answer_from": regex}                            answer = the regex's first group on the page
     also "links": {"target": T, "max": n} ({items}: "#N title (URL)" of the first matching links),
     "from_records": true ({n}: records collected), "answer_template", and "none_if" (regex the page
     must show) + "none_answer" for an empty result, "release_notes": n ({list}: a release page's first
     n note items, "; "-joined, or its notes text) and "from_notes": true ({notes}: the notes kept so far, " "-joined)
     and "files": true with answer_from r"# (\\d+) files?" (a code search: {files}: "path (URL)" of every
     matching file, which must all be on this view; {s}/{s1}: plural endings for the count)
     and "commits": {"target": T, "max": n} ({commits}: 'SHA7 "title" (URL)' of the first n commits listed)
     and "diff_files": true with answer_from whose LAST group is the "Files changed (N)" count (a pull request's
     files page: {diff_files}: every changed file's name in the file tree, which must all be on this view)
     and "runs": n ({runs}: 'WORKFLOW #N "title" STATUS (URL)' of an Actions page's first n workflow runs)
  {"op": "open_repo", "repo": "OWNER/NAME", "missing": M}   click the repository's link on the current page (a
                                                    repository list is scrolled for it). Not there: M "org" searches the
                                                    owner's repositories, "github" all of GitHub, none fails the demo
  A task with "needs_session" records signed in (webagent login), only on webagent.data.SIGNED_IN_REPOS.
  {"op": "expect", "pattern": regex}                 no action; the current view must match (else the demo fails)
     and "runs_max": n ({runs}: up to n runs of a filtered run list; none: "none_if" + "none_answer")
  {"op": "first", "target": T, "then": {URL: steps}}  click the first match on the page, go on with that URL's steps
  {"op": "scan"}                                     scroll to the page's last window
  {"op": "note", "answer_from": regex, "template": s}  note = template.format(regex groups; a missing one is 0)

    python scripts/demonstrate.py [--tasks DIR] [--plans FILE] [--out DIR] TASK_NAME ...

Several names can be recorded in parallel by running more than one process.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

from webagent.agent import run, save_episode
from webagent.browser import DEFAULT_SESSION, Browser
from webagent.data import signed_in_trainable
from webagent.outline import elements

ROOT = Path(__file__).resolve().parent.parent
NEXT = {"next", "next page"}


def api_descriptions(org):
    out = subprocess.check_output(["gh", "api", "--paginate", f"orgs/{org}/repos?per_page=100&type=public",
                                   "--jq", ".[] | {html_url, description}"], text=True)
    return {r["html_url"].lower(): r["description"] for r in map(json.loads, out.splitlines())}


class Oracle:
    page_ids = True  # reads elements() of the observation: aria refs
    def __init__(self, record_type, nav, is_item, max_pages=None, descriptions=None, limit=None, goto=None):
        self.record_type, self.nav, self.is_item = record_type, list(nav), is_item
        self.max_pages, self.descriptions = max_pages, descriptions or {}
        self.limit, self.goto, self.page, self.notes = limit, goto, 1, []
        self.state = None

    def set_context(self, observation, domains, records, record_type=None):
        self.obs, self.records = observation, records

    def _links(self):
        lines = self.obs["text"].splitlines()
        for ref, item in elements(self.obs).items():
            index = next(n for n, l in enumerate(lines) if re.match(rf"^(?:\d+\. |   )?\[{re.escape(ref)}\] ", l))
            yield ref, item, item["url"] or "", item["line"], index, lines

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
                records.append(self._record(ref, item, url, index, lines))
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

    def _record(self, ref, item, url, index, lines):
        """Ref extract item; the runtime reads name/tag/title from the link itself."""
        name = item["name"]
        if self.record_type == "repository":
            desc = self.descriptions.get(url.lower(), "missing")
            if desc == "missing":
                self.notes.append(f"no API entry for {url}")
                desc = None
            if desc is not None:
                desc = " ".join(desc.split())
                following = lines[index + 1].removeprefix("   ") if index + 1 < len(lines) else ""
                if desc not in following.split(" · "):  # truncated on the page: keep the visible text
                    pieces = following.split(" · ")
                    guess = pieces[1] if len(pieces) > 1 and pieces[0].startswith("Public") else None
                    self.notes.append(f"description differs from API for {name}: page piece {guess!r}")
                    desc = guess if guess and guess in self.obs["text"] else None
            return {"ref": ref, "description": desc}
        if self.record_type in ("issue", "pull_request"):
            return {"ref": ref, "state": self.state}
        if self.record_type in ("release", "commit", "changed_file", "project", "file"):
            return {"ref": ref}
        raise ValueError(self.record_type)


def matches(target, item, url):
    return (("url" not in target or re.fullmatch(target["url"], url or "", re.I))
            and ("name" not in target or re.search(target["name"], item["name"], re.I))
            and ("role" not in target or item["role"] == target["role"]))


def list_items(text, limit, width=160):
    """The first ``limit`` numbered list items of an outline: their text, element lines reduced to names."""
    items = []
    for line in text.splitlines():
        top = re.match(r"(\d+)\. (.*)", line)
        if top:
            if len(items) == limit:
                break
            items.append([])
            line = top.group(2)
        elif not (items and line.startswith("   ")) or line.strip().startswith("…"):
            if items and not line.startswith("   "):
                break
            continue
        element = re.match(r"\s*\[\w+\] \w+ \"(.*)\"(?: https?://\S+)?(?: \(disabled\))?$", line)
        items[-1].append(element.group(1) if element else line.strip())
    out = []
    for pieces in items:
        joined = re.sub(r"\s+", " ", " ".join(pieces).replace(" · ", " ")).strip()
        if len(joined) > width:
            joined = joined[:width].rsplit(" ", 1)[0] + " …"
        out.append(joined)
    return out


COMMIT_HEAD = re.compile(r"(?s)# Commit (?P<sha>[0-9a-f]{7})\n.*?(?:link \"commits by (?P<author>[^\"]+)\".*?)?"
                         r"(?:authored|committed) · (?P<date>\w{3} \d{1,2}, \d{4})"
                         r".*?\n(?P<n>[\d,]+) files? changed · .*?Lines changed: (?P<add>\d+) additions? & (?P<del>\d+) deletions?")
# "+2 · -0" shows only "+2": the counts come from the "Lines changed" text, printed with commas as GitHub does


def commit_answer(obs, title, files, shown=5):
    """UC7 answer from a commit page: 'SHA "title" by AUTHOR, DATE (URL). N files changed, +A -D: f1, f2.'
    ``files`` are the commit's basenames (the asked file first, which must be a link on the page); the
    answer names up to ``shown`` of those shown as links and counts the rest."""
    m = COMMIT_HEAD.search(obs["text"])
    if not m:
        raise RuntimeError("commit header not on the page")
    names = [f for f in files if f'link "{f}" ' in obs["text"]][:shown]
    if files[0] not in names:
        raise RuntimeError(f"changed file not on the page: {files[0]}")
    listed = ", ".join(names) + (f" and {len(files) - len(names)} more" if len(files) > len(names) else "")
    by = f" by {m['author']}" if m["author"] else ""
    n = m["n"]
    return (f'{m["sha"]} "{title}"{by}, {m["date"]} ({obs["url"]}). {n} file{"" if n == "1" else "s"} changed, '
            f'+{int(m["add"]):,} -{int(m["del"]):,}: {listed}.')


def latest_commits(links, target, limit):
    """'SHA7 "title" (URL); …' of the first ``limit`` commits on a commit list. GitHub splits a title into
    several links to the commit around "(#123)"; the title is their text up to the first other link."""
    titles, last = {}, None
    for ref, item, url, *_ in links:
        if matches(target, item, url) and (url not in titles or last == url):
            titles.setdefault(url, []).append(item["name"])
        last = url or last
    out = []
    for url, names in list(titles.items())[:limit]:
        title = re.sub(r"\s+", " ", " ".join(names)).strip().removesuffix("(").strip()
        out.append(f'{url.rsplit("/", 1)[1][:7]} "{title}" ({url})')
    return "; ".join(out)


DIFF = re.compile(r"https://github\.com/[^/]+/[^/]+/pull/\d+/(?:files|changes)#diff-[0-9a-f]{64}")
# One or two runs are not a numbered list.
RUN = re.compile(r'^(?:\d+\. )?\[[\w-]+\] link "(?P<title>(?:[^"\\]|\\.)*)" (?P<url>https://github\.com/[^/]+/[^/]+/actions/runs/\d+)\n'
                 r'(?:   )?(?P<status>[^:\n]+): · (?P<workflow>.+?) · #(?P<n>\d+)', re.M)


def diff_files(links):
    """A pull request's changed files, by the file tree's names: the first link to each ``#diff-`` anchor
    (the tree comes before the diffs, whose headers link the same anchors by full path)."""
    seen = {}
    for ref, item, url, *_ in links:
        if DIFF.fullmatch(url) and url not in seen:
            seen[url] = item["name"]
    return list(seen.values())


def workflow_runs(text, limit):
    """'WORKFLOW #N "title" STATUS (URL)' of the first ``limit`` runs listed on an Actions page."""
    runs = [f'{m["workflow"]} #{m["n"]} "{m["title"]}" {m["status"].strip()} ({m["url"]})' for m in RUN.finditer(text)]
    return runs[:limit]


def release_body(text, limit=5, width=400):
    """A release page's notes (between the "Commit abc1234" link and the Assets button): its first
    ``limit`` numbered items when the notes are a list, else the notes' text (links by name)."""
    lines = text.splitlines()
    start = next((i + 1 for i, l in enumerate(lines) if re.search(r'link "Commit [0-9a-f]{7}"', l)), None)
    if start is None:
        return []
    end = next((i for i in range(start, len(lines)) if re.search(r'button "Assets', lines[i])), len(lines))
    region = "\n".join(lines[start:end])
    if re.search(r"^\d+\. ", region, re.M):
        return list_items(region, limit)
    pieces = []
    for line in lines[start:end]:
        element = re.match(r"\s*\[\w+\] \w+ \"(.*)\"(?: https?://\S+)?(?: \(disabled\))?$", line)
        pieces.append(element.group(1) if element else line.strip())
    joined = re.sub(r"\s+", " ", " ".join(pieces).replace(" · ", " ")).strip()
    if len(joined) > width:
        joined = joined[:width].rsplit(" ", 1)[0] + " …"
    return [joined] if joined else []


class StepOracle(Oracle):
    """Follows a generic plan (see the module docstring), one action per call."""

    def __init__(self, steps, record_type=None, descriptions=None):
        super().__init__(record_type or "repository", [], None, descriptions=descriptions)
        self.steps = [dict(s) for s in steps]
        self.kept = []  # texts of the note actions taken

    def _find(self, target):
        return next((ref for ref, item, url, *_ in self._links() if matches(target, item, url)
                     and not item["disabled"]), None)

    def predict(self, messages):
        more_below = self.obs["window"] < self.obs["windows"] - 1
        while self.steps:
            step = self.steps[0]
            op = step["op"]
            if op == "navigate":
                self.steps.pop(0)
                return {"type": "navigate", "url": step["url"]}
            if op in ("click", "fill"):
                ref = self._find(step["target"])
                if ref is None:
                    if more_below:
                        return {"type": "scroll", "direction": "down"}
                    raise RuntimeError(f"{op} target not found: {step['target']}")
                self.steps.pop(0)
                if op == "click":
                    return {"type": "click", "target_id": ref}
                return {"type": "fill", "target_id": ref, "text": step["text"], "submit": step.get("submit", True)}
            if op == "extract":
                self.state = step.get("state")
                limit, collected = step.get("limit"), {r["url"].rstrip("/") for r in self.records}
                if limit is None or len(self.records) < limit:
                    records, seen = [], set()
                    for ref, item, url, line, index, lines in self._links():
                        key = (url or "").rstrip("/")
                        if url and key not in collected and key not in seen and matches(step["target"], item, url):
                            seen.add(key)
                            records.append(self._record(ref, item, url, index, lines))
                    if limit is not None:
                        records = records[:limit - len(self.records)]
                    if records:
                        return {"type": "extract", "records": records}
                    if more_below and (limit is None or len(self.records) < limit):
                        return {"type": "scroll", "direction": "down"}
                    if self.page < step.get("pages", 1) and (limit is None or len(self.records) < limit):
                        for ref, item, url, *_ in self._links():
                            if item["role"] == "link" and item["name"].strip().lower() in NEXT and not item["disabled"]:
                                self.page += 1
                                return {"type": "click", "target_id": ref}
                self.steps.pop(0)
                self.page = 1
                continue
            if op == "walk":
                target, here = step["url"].rstrip("/"), self.obs["url"].rstrip("/")
                if here == target:
                    self.steps.pop(0)
                    continue
                folder = target.replace("/blob/", "/tree/", 1)
                best = None
                for ref, item, url, *_ in self._links():
                    u = (url or "").rstrip("/")
                    if (u == target or ("/tree/" in u and folder.startswith(u + "/"))) and len(u) > len(here) \
                            and (best is None or len(u) > len(best[1])):
                        best = (ref, u)
                if best:
                    return {"type": "click", "target_id": best[0]}
                if more_below:
                    return {"type": "scroll", "direction": "down"}
                raise RuntimeError(f"no folder link toward {target}")
            if op == "open_repo":
                owner, name = step["repo"].split("/")
                click = {"op": "click", "target": {"url": re.escape(f"https://github.com/{step['repo']}"), "role": "link"}}
                if self._find(click["target"]) is not None:
                    self.steps[:1] = [click]
                    continue
                if more_below and re.search(r"/orgs/[^/]+/repositories", self.obs["url"]):
                    return {"type": "scroll", "direction": "down"}
                search = {"org": f"https://github.com/orgs/{owner}/repositories?q={name}",
                          "github": f"https://github.com/search?q={name}&type=repositories"}.get(step.get("missing"))
                if search is None:
                    raise RuntimeError(f"no link to {step['repo']} on the start page")
                self.steps[:1] = [{"op": "navigate", "url": search}, click]
                continue
            if op == "expect":  # no action: the page must show this now (the empty first search of a retry)
                if not re.search(step["pattern"], self.obs["text"]):
                    raise RuntimeError(f"expected on the page: {step['pattern']}")
                self.steps.pop(0)
                continue
            if op == "first":
                found = next(((ref, url) for ref, item, url, *_ in self._links() if matches(step["target"], item, url)), None)
                if not found or found[1] not in step["then"]:
                    raise RuntimeError(f"no steps for the first match: {found and found[1]}")
                self.steps[:1] = [dict(s) for s in step["then"][found[1]]]
                return {"type": "click", "target_id": found[0]}
            if op == "scan":  # look through the rest of the page
                if more_below:
                    return {"type": "scroll", "direction": "down"}
                self.steps.pop(0)
                continue
            if op == "note":
                found = re.search(step["answer_from"], self.obs["text"])
                if not found:
                    if more_below:
                        return {"type": "scroll", "direction": "down"}
                    raise RuntimeError(f"note pattern not on the page: {step['answer_from']}")
                self.steps.pop(0)
                self.kept.append(step["template"].format(*(g if g is not None else "0" for g in found.groups())))
                return {"type": "note", "text": self.kept[-1]}
            if op == "finish":
                if step.get("answer_from") or step.get("links") or "from_records" in step \
                        or step.get("release_notes") or step.get("from_notes") or step.get("commit") or step.get("files") \
                        or step.get("commits") or step.get("diff_files") or step.get("runs") or step.get("runs_max"):
                    groups, fmt = [], {"n": len(self.records)}
                    if step.get("answer_from"):
                        found = re.search(step["answer_from"], self.obs["text"])
                        if not found:
                            if more_below:
                                return {"type": "scroll", "direction": "down"}
                            raise RuntimeError(f"answer pattern not on the page: {step['answer_from']}")
                        groups = list(found.groups())
                    empty = False
                    if step.get("links"):  # name the first matching result links: "#N title URL"
                        spec, picked = step["links"], {}
                        for ref, item, url, *_ in self._links():
                            if matches(spec["target"], item, url) and url not in picked:
                                picked[url] = item["name"]
                        items = list(picked.items())[:spec.get("max", 3)]
                        fmt["items"] = "; ".join(f"#{u.rsplit('/', 1)[1]} {name} ({u})" for u, name in items)
                        empty = not items
                    if "from_records" in step:
                        empty = not self.records
                    if step.get("release_notes"):
                        listed = release_body(self.obs["text"], step["release_notes"])
                        if not listed:
                            raise RuntimeError("no release notes on the page")
                        fmt["list"] = "; ".join(listed)
                    if step.get("from_notes"):
                        fmt["notes"] = " ".join(self.kept)
                    if step.get("commit"):
                        fmt["commit"] = commit_answer(self.obs, **step["commit"])
                    if step.get("commits"):
                        fmt["commits"] = latest_commits(self._links(), step["commits"]["target"], step["commits"]["max"])
                        if len(re.findall(r"/commits?/[0-9a-f]{40}\)", fmt["commits"])) != step["commits"]["max"]:
                            raise RuntimeError("too few commits on the page")
                    if step.get("diff_files"):
                        names = diff_files(self._links())
                        if len(names) != int(groups[-1]):
                            if more_below:
                                return {"type": "scroll", "direction": "down"}
                            raise RuntimeError(f"{len(names)} changed files in the tree, the page counts {groups[-1]}")
                        fmt["diff_files"] = ", ".join(names)
                        fmt["s"] = "" if groups[-1] == "1" else "s"
                    if step.get("runs"):
                        runs = workflow_runs(self.obs["text"], step["runs"])
                        if len(runs) < step["runs"]:
                            raise RuntimeError(f"{len(runs)} workflow runs on this view")
                        fmt["runs"] = "; ".join(runs)
                    if step.get("runs_max"):
                        runs = workflow_runs(self.obs["text"], step["runs_max"])
                        fmt["runs"], empty = "; ".join(runs), not runs
                    if step.get("files"):  # code search: every matching file, linked to its first match
                        found = {}
                        for ref, item, url, *_ in self._links():
                            m = re.fullmatch(r"https://github\.com/[^/]+/[^/]+/blob/[0-9a-f]{40}/([^?#]+)(?:\?plain=1)?#L\d+", url or "")
                            if m and m.group(1) == item["name"] and item["name"] not in found:
                                found[item["name"]] = url
                        if len(found) != int(groups[0]):
                            raise RuntimeError(f"{len(found)} file links on this view, the page counts {groups[0]}")
                        fmt["files"] = ", ".join(f"{path} ({url})" for path, url in found.items())
                        fmt["s"], fmt["s1"] = ("", "s") if groups[0] == "1" else ("s", "")
                    if empty:  # only when the page says so (a list still loading also has no links)
                        if not re.search(step["none_if"], self.obs["text"]):
                            if more_below:
                                return {"type": "scroll", "direction": "down"}
                            raise RuntimeError(f"no results and no empty-list text: {step['none_if']}")
                        step["answer"] = step["none_answer"]
                    else:
                        step["answer"] = step.get("answer_template", "{0}").format(*groups, **fmt)
                missing = [t for t in step.get("evidence", []) if t.lower() not in self.obs["text"].lower()]
                if missing:
                    if more_below:
                        return {"type": "scroll", "direction": "down"}
                    raise RuntimeError(f"answer evidence not on the page: {missing}")
                self.steps.pop(0)
                action = {"type": "finish", "status": step.get("status", "complete")}
                if step.get("answer"):
                    action["answer"] = step["answer"]
                return action
            raise ValueError(f"unknown op {op}")
        raise RuntimeError("plan ended without finish")


def org_repo(org):
    return lambda item, url: item["role"] == "link" and re.fullmatch(rf"https://github\.com/{org}/[^/?#]+", url, re.I)


def repos_tab(org):
    return ("Repositories tab", lambda item, url: re.fullmatch(rf"https://github\.com/orgs/{org}/repositories", url, re.I))


def named(kind, value):
    value = value.lower()
    test = (lambda n: n.startswith(value)) if kind == "prefix" else (lambda n: value in n)
    return lambda item: test(item["name"].lower())


def oracle(spec):
    if "steps" in spec:
        repo = spec.get("record_type", "repository") == "repository" and "org" in spec
        return StepOracle(spec["steps"], spec.get("record_type"), api_descriptions(spec["org"]) if repo else None)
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


def record(name, plans, tasks="tasks/github", out="data/episodes"):
    task = json.loads((ROOT / tasks / f"{name}.json").read_text())
    policy = oracle(plans[name])
    session = None
    if task.get("needs_session"):  # signed in: only on a repository the user chose for training (webagent.data)
        if not signed_in_trainable(task["start_url"]):
            raise ValueError(f"signed-in demo outside SIGNED_IN_REPOS: {task['start_url']}")
        session = DEFAULT_SESSION
    with Browser(task["domains"], session=session) as browser:
        browser.open(task["start_url"])
        episode = run(browser, policy, task["instruction"], task["domains"], 40, task["group"], task.get("record_type"))
    if session:
        episode["signed_in"] = True
    episode["task_file"] = f"{tasks}/{name}.json"
    episode["recorder"] = "scripted demonstrator (scripts/demonstrate.py); needs review"
    save_episode(episode, ROOT / out / f"{name}-001.json")
    actions = " ".join(s["action"]["type"][0] for s in episode["steps"])
    print(json.dumps({"task": name, "status": episode["status"], "error": episode["error"],
                      "records": len(episode["records"]), "actions": actions, "notes": policy.notes},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="tasks/github")
    parser.add_argument("--plans", default="scripts/demonstrations.json")
    parser.add_argument("--out", default="data/episodes")
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    plans = json.loads((ROOT / args.plans).read_text())
    for name in args.names:
        try:
            record(name, plans, args.tasks, args.out)
        except Exception as exc:
            print(json.dumps({"task": name, "status": "script-error", "error": f"{type(exc).__name__}: {exc}"}), flush=True)
