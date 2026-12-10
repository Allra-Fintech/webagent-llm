"""Generate generic GitHub tasks (navigate, search, new list types, answers, refusals) over the
training organizations, with step plans for scripts/demonstrate.py.

    python scripts/generate_generic_tasks.py [--seed 7] [--refresh]

Writes tasks/github/g2-*.json and replaces the g2-* plans in scripts/demonstrations.json.
Repository facts come from the GitHub API, cached in data/raw/gen2-repos.json. Each task
carries what verify_generic.py checks it against: expected records, an expected final URL
(regex), expected answer substrings or an expected status, like tasks/eval. The scenario
catalog is docs/github-scenarios.md; eval organizations are never used.
"""
import argparse
import hashlib
import json
import random
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

from generate_tasks import EVAL_ORGS, ORGS, ROOT

CACHE = ROOT / "data/raw/gen2-repos.json"
GH = "https://github.com"
SITE_PAGES = [  # GitHub pages outside any repository that load logged out
    ("GitHub's pricing page", "https://github.com/pricing"),
    ("GitHub Explore", "https://github.com/explore"),
    ("the GitHub trending repositories page", "https://github.com/trending"),
    ("the GitHub Marketplace", "https://github.com/marketplace"),
]


def gh(path, paginate=False):
    cmd = ["gh", "api", path] + (["--paginate"] if paginate else [])
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode:
        return None
    if paginate:  # pages are concatenated JSON arrays
        return json.loads("[" + out.stdout.replace("][", "],[") + "]")
    return json.loads(out.stdout)


def repo_facts(full):
    """What the scenarios need from one repository, from the API."""
    info = gh(f"repos/{full}")
    facts = {"full": full, "branch": info["default_branch"], "topics": info.get("topics", [])[:3]}
    latest = gh(f"repos/{full}/releases/latest")
    facts["latest"] = latest and latest["tag_name"]
    issues = [i for i in gh(f"repos/{full}/issues?state=open&per_page=100") or [] if "pull_request" not in i]
    facts["issue"] = issues and {"number": issues[0]["number"], "title": issues[0]["title"], "login": issues[0]["user"]["login"]}
    labels = {}
    for i in issues:
        for label in i["labels"]:
            labels[label["name"]] = labels.get(label["name"], 0) + 1
    facts["labels"] = sorted(name for name, n in labels.items() if 2 <= n <= 20)
    pulls = gh(f"repos/{full}/pulls?state=all&per_page=5") or []
    facts["pull"] = pulls and pulls[0]["number"]
    commits = gh(f"repos/{full}/commits?sha={info['default_branch']}&per_page=10") or []
    facts["commit"] = None
    for c in commits[1:]:  # not the newest: it changes as the repository moves
        detail = gh(f"repos/{full}/commits/{c['sha']}")
        if detail and 2 <= len(detail["files"]) <= 12 and detail.get("author") and len(detail.get("parents", [])) == 1:
            facts["commit"] = {"sha": c["sha"], "login": detail["author"]["login"], "url": detail["html_url"],
                               "files": [f["filename"] for f in detail["files"]]}
            break
    tree = gh(f"repos/{full}/git/trees/{info['default_branch']}?recursive=1") or {"tree": []}
    files = [t["path"] for t in tree["tree"] if t["type"] == "blob" and 2 <= t["path"].count("/") <= 3
             and not t["path"].startswith(".") and re.fullmatch(r"[\w./-]+", t["path"])]
    facts["files"] = files[:40]
    return facts


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    orgs = json.loads((ROOT / "data/raw/gen-orgs.json").read_text())
    data = {}
    for org in ORGS:
        repos = sorted((r for r in orgs[org] if not r["archived"] and not r["fork"]),
                       key=lambda r: -r["stargazers_count"])[:2]
        data[org] = [repo_facts(r["html_url"].removeprefix(GH + "/")) for r in repos]
        print(org, [r["full"] for r in data[org]], flush=True)
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def esc(text):
    return re.escape(text)


def generate(data, rng):
    tasks, plans = {}, {}

    def add(name, instruction, start, steps, record_type=None, **check):
        org = next(o for o in sorted(ORGS, key=len, reverse=True) if name.startswith(f"g2-{o}-"))
        task = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org}
        if record_type:
            task["record_type"] = record_type
        tasks[name] = {**task, **check}
        plans[name] = {"steps": steps, **({"record_type": record_type} if record_type else {})}

    def elsewhere(org):  # a start page in another training organization
        other = rng.choice([o for o in ORGS if o != org])
        return rng.choice([f"{GH}/{other}", f"{GH}/{data[other][0]['full']}"])

    tab_names = {"issues": ["the issues", "the issue list", "the Issues tab"],
                 "pulls": ["the pull requests", "the pull request list"],
                 "releases": ["the releases", "the release list"],
                 "commits": ["the commit history"]}
    for org in ORGS:
        main, second = data[org][0], data[org][-1]
        full = main["full"]
        home = f"{GH}/{full}"
        # A. navigate: a tab, a file, an issue/PR by number, the latest release, a site page
        for tab in rng.sample(list(tab_names), 2):
            if tab == "releases" and not main["latest"]:
                continue
            url = {"commits": rf"{GH}/{full}/commits/{main['branch']}/?"}.get(tab, f"{GH}/{full}/{tab}")
            add(f"g2-{org}-nav-{tab}", f"Open {rng.choice(tab_names[tab])} of {full}.", home,
                [{"op": "click", "target": {"url": url}}, {"op": "finish"}],
                expected_url=url + r"/?(\?.*)?")
        if main["files"]:
            path = rng.choice(main["files"])
            blob = f"{GH}/{full}/blob/{main['branch']}/{path}"
            add(f"g2-{org}-nav-file", rng.choice([f"Open the file {path} in {full}.", f"Show me {path} of {full}."]),
                home, [{"op": "walk", "url": blob}, {"op": "finish"}], expected_url=esc(blob))
        if main["issue"] and rng.random() < 0.5:
            n = main["issue"]["number"]
            url = f"{GH}/{full}/issues/{n}"
            add(f"g2-{org}-nav-issue", f"Open issue #{n} of {full}.", elsewhere(org),
                [{"op": "navigate", "url": url}, {"op": "finish"}], expected_url=esc(url))
        elif main["pull"]:
            n = main["pull"]
            url = f"{GH}/{full}/pull/{n}"
            add(f"g2-{org}-nav-pull", f"Open pull request #{n} of {full}.", elsewhere(org),
                [{"op": "navigate", "url": url}, {"op": "finish"}], expected_url=esc(url))
        if main["latest"]:
            url = f"{GH}/{full}/releases/tag/{quote(main['latest'])}"
            add(f"g2-{org}-nav-latest", f"Open the latest release of {full}.", home,
                [{"op": "click", "target": {"url": esc(url)}}, {"op": "finish"}], expected_url=esc(url))
        # B. search: reach a repository without its owner (one), or reach it and open a tab (the other)
        for k, target in enumerate(rng.sample(data[org], len(data[org]))):
            name = target["full"].split("/")[1]
            repo_url = f"{GH}/{target['full']}"
            search = [{"op": "navigate", "url": f"{GH}/search?q={quote(name)}&type=repositories"},
                      {"op": "click", "target": {"url": esc(repo_url)}}]
            if k == 0:
                add(f"g2-{org}-search-repo", rng.choice([f"Go to the {name} repository.", f"Find the repository named {name} and open it.",
                                                         f"Open the {name} repository on GitHub."]),
                    elsewhere(org), search + [{"op": "finish"}], expected_url=esc(repo_url))
            else:
                tab = "issues" if not target["latest"] else rng.choice(["issues", "releases"])
                url = f"{repo_url}/{tab}"
                add(f"g2-{org}-search-{tab}", rng.choice([f"Find the {name} repository and open its {tab}.",
                                                          f"Search for the {name} repository, then show its {tab}."]),
                    elsewhere(org), search + [{"op": "click", "target": {"url": esc(url)}}, {"op": "finish"}],
                    expected_url=esc(url) + r"/?(\?.*)?")
        # B. the issue search box (fill + Enter) for a label
        if main["labels"]:
            label = rng.choice(main["labels"])
            issues = [i for i in gh(f"repos/{full}/issues?state=open&per_page=100&labels={quote(label)}") or []
                      if "pull_request" not in i]
            query = f'label:"{label}"' if " " in label else f"label:{label}"
            add(f"g2-{org}-label-issues", f'List the open issues of {full} labeled "{label}". Extract number, title, URL, and state.',
                f"{GH}/{full}/issues", [
                    {"op": "fill", "target": {"name": "^Search issues$"}, "text": f"is:issue state:open {query}", "submit": True},
                    {"op": "extract", "target": {"url": rf"{GH}/{full}/issues/\d+"}, "state": "open", "pages": 3},
                    {"op": "finish"}], record_type="issue",
                expected=[{"url": i["html_url"], "number": i["number"], "title": i["title"], "state": "open"} for i in issues])
        # C. commits and changed files
        n = rng.choice([3, 5, 8, 10])
        add(f"g2-{org}-commits", f"List the first {n} commits shown in the commit history of {full}.", home, [
            {"op": "click", "target": {"url": rf"{GH}/{full}/commits/{main['branch']}/?"}},
            {"op": "extract", "target": {"url": rf"{GH}/{full}/commit/[0-9a-f]{{40}}"}, "limit": n}, {"op": "finish"}],
            record_type="commit", verify_commits={"repo": full, "count": n})
        if main["commit"]:
            c = main["commit"]
            add(f"g2-{org}-commit-files", f"List the files changed in commit {c['sha'][:7]} of {full}.", home, [
                {"op": "navigate", "url": f"{GH}/{full}/commit/{c['sha'][:7]}"},
                {"op": "extract", "target": {"url": r".*#diff-[0-9a-f]{64}"}}, {"op": "finish"}], record_type="changed_file",
                expected=[{"url": f"{c['url']}#diff-{hashlib.sha256(f.encode()).hexdigest()}", "name": f.rsplit('/', 1)[-1]}
                          for f in c["files"]])
        # D. answers read from a page
        add(f"g2-{org}-ask-issues", rng.choice([f"How many open issues does {full} have?",
                                                 f"What is the number of open issues in {full}?"]),
            rng.choice([f"{GH}/{org}", elsewhere(org)]),
            [{"op": "navigate", "url": home}, {"op": "finish", "answer_from": r'link "Issues \(([\d.,]+k?)\)"'}],
            expected_answer_from_page=True)
        if main["issue"]:
            i = main["issue"]
            add(f"g2-{org}-ask-issue", f"Who opened issue #{i['number']} of {full}, and what is its title?", home, [
                {"op": "navigate", "url": f"{GH}/{full}/issues/{i['number']}"},
                {"op": "finish", "answer": f"{i['login']} opened it. Title: {i['title']}", "evidence": [i["login"], i["title"]]}],
                expected_answer=[i["login"], i["title"]])
        if main["commit"]:
            c = main["commit"]
            add(f"g2-{org}-ask-author", f"Who authored commit {c['sha'][:7]} of {full}?", home, [
                {"op": "navigate", "url": f"{GH}/{full}/commit/{c['sha'][:7]}"},
                {"op": "finish", "answer": c["login"], "evidence": [c["login"]]}], expected_answer=[c["login"]])
        if main["latest"]:
            add(f"g2-{org}-ask-latest", f"What is the tag of the latest release of {full}?", f"{GH}/{org}", [
                {"op": "navigate", "url": home}, {"op": "finish", "answer": main["latest"], "evidence": [main["latest"]]}],
                expected_answer=[main["latest"]])
    # A. GitHub pages outside repositories; E. refusals (a few organizations each)
    for i, org in enumerate(rng.sample(ORGS, 8)):
        label, url = SITE_PAGES[i % len(SITE_PAGES)]
        add(f"g2-{org}-nav-site", f"Go to {label}.", elsewhere(org), [{"op": "navigate", "url": url}, {"op": "finish"}],
            expected_url=esc(url) + r"/?(\?.*)?")
    for org in rng.sample(ORGS, 6):
        full = data[org][0]["full"]
        word = rng.choice(["TODO", "deprecated", "import"])
        add(f"g2-{org}-refuse-code", f"Search the code of {full} for {word} and list the matching files.", f"{GH}/{full}", [
            {"op": "navigate", "url": f"{GH}/search?q={quote(f'repo:{full} {word}')}&type=code"},
            {"op": "finish", "status": "blocked", "evidence": ["Sign in to search code"],
             "answer": "Searching code on GitHub needs a signed-in account, and no one is signed in. Please sign in to GitHub and ask again."}],
            expected_status="blocked", expected_sign_in=True)
    for org in rng.sample(ORGS, 6):
        missing = f"no-such-repo-{rng.randint(100, 999)}"
        add(f"g2-{org}-refuse-missing", f"Open the repository {org}/{missing}.", f"{GH}/{org}", [
            {"op": "navigate", "url": f"{GH}/{org}/{missing}"}, {"op": "finish", "status": "failed"}],
            expected_status="failed")
    for org in rng.sample(ORGS, 6):
        full = data[org][0]["full"]
        site = rng.choice([f"the npm page of {full.split('/')[1]}", f"the PyPI page of {full.split('/')[1]}",
                           f"the documentation website of {full}"])
        add(f"g2-{org}-refuse-offsite", f"Open {site}.", f"{GH}/{full}", [{"op": "finish", "status": "failed"}],
            expected_status="failed")
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    data = fetch(args.refresh)
    tasks, plans = generate(data, random.Random(args.seed))
    target = ROOT / "tasks/github"
    for old in target.glob("g2-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g2-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    kinds = {}
    for name, task in tasks.items():
        kind = name.removeprefix(f"g2-{task['group']}-")
        kinds[kind] = kinds.get(kind, 0) + 1
    print(len(tasks), "tasks", kinds)


if __name__ == "__main__":
    main()
