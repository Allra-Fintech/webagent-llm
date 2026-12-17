"""Generate batch g12 for v27: lists asked for without a count, and repositories named without their owner.

    python scripts/generate_g12_tasks.py [--seed 27] [--refresh]

Why: on 2026-12-17 v26 was asked by hand, from an organization page, for "current commits in REPO" and
"current commits in OWNER/REPO". The first searched `repo:REPO` (GitHub needs OWNER/REPO) and answered from
the wrong page; the second opened the commits page and finished complete with nothing. Asked what REPO does
on the organization's repository list, which linked it, v26 searched all of GitHub and opened another owner's
repository. All 23 commit-list
demos say "List the first N commits shown in …", and 31 g5 demos search all of GitHub for a bare name even
when they start on the owner's own page.

  recent : "give me current commits in OWNER/REPO", also issues, pull requests and releases. No count means
           every item on the first page of the list (about 35 commits, 3 outline windows).
  bare   : the same requests, "open REPO's commits" and "what does REPO do" (the About text), with only the
           repository's name, from a page that links it: the owner's page or a page of its repository list
           (scrolled when the link is further down). Click that link. When the page does not show it, the
           request says "in this organization": search there (/orgs/OWNER/repositories?q=NAME) and click it.
  In both, some commit requests keep the default record type (repository), which cannot extract commits: the
  answer then names the latest 3 with links, as the interactive console needs without ":type commit".

Training organizations only (generate_tasks.ORGS). API facts are cached in data/raw/gen12-repos.json. Writes
tasks/github/g12-*.json and replaces the g12-* plans in scripts/demonstrations.json. Check the recorded
demos with scripts/verify_generic.py.
"""
import argparse
import json
import random
import re
from collections import Counter

from generate_generic_tasks import GH, gh
from generate_tasks import EVAL_ORGS, ORGS, PAGE, ROOT

CACHE = ROOT / "data/raw/gen12-repos.json"
NOUN = {"commit": "commits", "issue": "issues", "pull_request": "pull requests", "release": "releases"}
TAB = {"commit": "commits", "issue": "issues", "pull_request": "pulls", "release": "releases"}
LIST = ["give me {when} {noun} in {repo}", "Give me the {when} {noun} of {repo}.", "Show me {when} {noun} in {repo}.",
        "show the {when} {noun} of {repo}", "List the {when} {noun} of {repo}.", "Get {when} {noun} from {repo}.",
        "{when} {noun} in {repo}", "I want to see the {when} {noun} in {repo}.", "What are the {when} {noun} in {repo}?"]
WHEN = {"commit": ["current", "recent", "latest", "newest", "most recent"], "release": ["recent", "latest", "newest"],
        "issue": ["current open", "recent open", "latest open"], "pull_request": ["current open", "recent open", "latest open"]}
ABOUT = ["check the {repo} and let me know what it does", "What does {repo} do?", "Tell me what {repo} is for.",
         "what is {repo}?", "Take a look at {repo} and summarize what it does.", "Explain what the {repo} repository does.",
         "Check {repo} and tell me what it is about."]
HERE = [" in this organization", " (it is in this organization)", " in this org"]
OPEN = ["Open the {noun} of {repo}.", "Go to the {noun} page of {repo}.", "Open {repo}'s {noun}.", "Take me to {repo}'s {noun}."]


def facts(full):
    info = gh(f"repos/{full}")
    if not info:
        return None
    issues = gh(f"repos/{full}/issues?state=open&per_page=100") or []
    return {"full": info["full_name"], "branch": info["default_branch"], "about": " ".join((info["description"] or "").split()),
            "commit": len(gh(f"repos/{full}/commits?per_page=10") or []),
            "issue": sum("pull_request" not in i for i in issues), "pull_request": sum("pull_request" in i for i in issues),
            "release": len([r for r in gh(f"repos/{full}/releases?per_page=10") or [] if not r["draft"]])}


def fetch(refresh, rng):
    """Per organization: 3 of its most starred repositories (recent), and for bare names repositories by where
    they show: "home" (last pushed, on the owner's page), "list" (with the list page) and "hidden" (neither)."""
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    orgs, data = json.loads((ROOT / "data/raw/gen-orgs.json").read_text()), {}
    for org in ORGS:
        names = [r["html_url"].removeprefix(GH + "/") for r in sorted(orgs[org], key=lambda r: -r["stargazers_count"])
                 if not r["archived"] and not r["fork"] and r["name"].lower() != org and not r["name"].startswith(".")]
        pushed = [r["full_name"] for r in gh(f"orgs/{org}/repos?type=public&sort=pushed&per_page=100")]
        page = {full: i // PAGE + 1 for i, full in enumerate(pushed)}
        known = [n for n in pushed if n.lower() in {x.lower() for x in names}]
        home, hidden = [n for n in known if pushed.index(n) < 8], [n for n in known if pushed.index(n) >= 16]
        pools = {"recent": rng.sample(names[:8], min(3, len(names[:8]))), "home": rng.sample(home, min(3, len(home))),
                 "list": rng.sample(known, min(4, len(known))), "hidden": rng.sample(hidden, min(2, len(hidden)))}
        data[org] = {k: [{**f, "page": page.get(f["full"], 1)} for f in map(facts, v) if f and f["commit"] >= 3]
                     for k, v in pools.items()}
        print(org, {k: [f["full"] for f in v] for k, v in data[org].items()}, flush=True)
    CACHE.write_text(json.dumps(data, indent=1) + "\n")
    return data


def item_url(full, kind):
    path = {"commit": r"commit/[0-9a-f]{40}", "issue": r"issues/\d+", "pull_request": r"pull/\d+",
            "release": r"releases/tag/[^/?#]+"}[kind]
    return rf"{GH}/{re.escape(full)}/{path}"


def tab_url(repo, kind):
    """The repository page's own link to a list."""
    full = re.escape(repo["full"])
    return rf"{GH}/{full}/commits/{re.escape(repo['branch'])}/?" if kind == "commit" else rf"{GH}/{full}/{TAB[kind]}"


def result(repo, kind, typed):
    """Steps on the list page, and the task's checks."""
    full = repo["full"]
    if not typed:
        return [{"op": "finish", "commits": {"target": {"url": item_url(full, "commit")}, "max": 3},
                 "answer_template": f"Latest commits in {full}: {{commits}}"}], {"verify_latest_commits": {"repo": full, "count": 3}}
    state = {"state": "open"} if kind in ("issue", "pull_request") else {}
    return [{"op": "extract", "target": {"url": item_url(full, kind), "role": "link"}, **state}, {"op": "finish"}], {
        "verify_first_page": {"repo": full, "kind": kind}}


def generate(data, rng):
    tasks, plans, count = {}, {}, Counter()

    def add(family, org, instruction, start, steps, kind=None, **check):
        count[(org, family)] += 1
        name = f"g12-{org}-{family}-{count[(org, family)]}"
        typed = {"record_type": kind} if kind else {}
        tasks[name] = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org, **typed, **check}
        plans[name] = {"steps": steps, **typed}

    def ask(repo, kind):
        text = rng.choice(LIST).format(when=rng.choice(WHEN[kind]), noun=NOUN[kind], repo=repo)
        return text[0].upper() + text[1:] if rng.random() < 0.5 else text

    for org in ORGS:
        def pick(pool, kind):
            return rng.choice([r for r in data[org][pool] if r[kind] >= 2] or [None])

        def other_kinds(pool, n):
            kinds = [k for k in ("issue", "pull_request", "release") if pick(pool, k)]
            return rng.sample(kinds, min(n, len(kinds)))

        # recent: OWNER/REPO, no count. One commit list and one answer from the repository page, one each from elsewhere.
        for kind, typed, home in [("commit", True, True), ("commit", True, False), ("commit", False, True),
                                  ("commit", False, False)] + [(k, True, rng.random() < 0.5) for k in other_kinds("recent", 2)]:
            repo = pick("recent", kind)
            if not repo:
                continue
            full = repo["full"]
            if home:
                start, go = f"{GH}/{full}", [{"op": "click", "target": {"url": tab_url(repo, kind)}}]
            else:
                away = rng.choice([o for o in ORGS if o != org])
                start = rng.choice([f"{GH}/{org}", f"{GH}/orgs/{org}/repositories", f"{GH}/{away}", GH])
                go = [{"op": "navigate", "url": f"{GH}/{full}/{TAB[kind]}"}]
            steps, check = result(repo, kind, typed)
            add("recent", org, ask(full, kind), start, go + steps, kind if typed else None, **check)

        # bare: REPO only, from a page of its owner.
        def bare(kinds, build):
            """One task for the first kind a repository of a (random) start has; build(repo, kind, name) completes it."""
            for where in rng.sample(["list"] * 5 + ["home"] * 3 + ["hidden"] * 2, 10):
                for kind in kinds:
                    repo = rng.choice([r for r in data[org][where] if (r["about"] if kind == "about" else r[kind] >= 2)] or [None])
                    if repo:
                        start = f"{GH}/{org}"
                        if where == "list":
                            start = f"{GH}/orgs/{org}/repositories" + (f"?page={repo['page']}" if repo["page"] > 1 else "")
                        text, steps, typed, check = build(repo, kind, repo["full"].split("/")[1])
                        if where == "hidden":
                            end = re.search(r"[.?]?$", text).start()
                            text = text[:end] + rng.choice(HERE) + text[end:]
                        find = {"op": "open_repo", "repo": repo["full"], **({"missing": "org"} if where == "hidden" else {})}
                        add("bare", org, text, start, [find] + steps, typed, **check)
                        return

        def listed(typed):
            def build(repo, kind, name):
                steps, check = result(repo, kind, typed)
                return ask(name, kind), [{"op": "click", "target": {"url": tab_url(repo, kind)}}] + steps, kind if typed else None, check
            return build

        def opened(repo, kind, name):  # "Open ..." still only opens the page, also when the record type could extract it
            return (rng.choice(OPEN).format(noun=NOUN[kind], repo=name),
                    [{"op": "click", "target": {"url": tab_url(repo, kind)}}, {"op": "finish"}],
                    kind if rng.random() < 0.5 else None, {"expected_url": tab_url(repo, kind) + r"(\?.*)?"})

        def about(repo, kind, name):
            return (rng.choice(ABOUT).format(repo=name),
                    [{"op": "finish", "evidence": ["# About", repo["about"]], "answer": f"{repo['full']}: {repo['about']} ({GH}/{repo['full']})"}],
                    None, {"expected_answer": [repo["about"], f"{GH}/{repo['full']}"]})

        others = rng.sample(["issue", "pull_request", "release"], 3)
        for kinds, build in [(["commit"], listed(True)), (["commit"], listed(False)), (others, listed(True)),
                             (rng.sample(list(NOUN), 4), opened), (["about"], about), (["about"], about)]:
            bare(kinds, build)
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    tasks, plans = generate(fetch(args.refresh, random.Random(args.seed)), random.Random(args.seed))
    target = ROOT / "tasks/github"
    for old in target.glob("g12-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g12-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter((n.rsplit("-", 2)[-2], t.get("record_type", "answer" if "verify_latest_commits" in t else "about" if "expected_answer" in t else "open"))
                                       for n, t in tasks.items()))


if __name__ == "__main__":
    main()
