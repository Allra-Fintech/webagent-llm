"""Generate batch g13 for v28: the v27 eval misses (docs/use-cases.md, v27 row).

    python scripts/generate_g13_tasks.py [--seed 28] [--refresh]

  home   : a repository named without its owner, linked on the organization's own page (the first page an
           organization shows): click that link, then the commits / a list / the About text. v27 asked for
           "commits in website" on github.com/pallets navigated to /pallets/commits instead.
  hidden : the same for a repository the start page does not show, said to be "in this organization":
           search the organization's repositories (/orgs/OWNER/repositories?q=NAME) and click the result.
           v27 navigated to /orgs/remix-run/history. g12 had at most 2 of these per organization.
  retry  : (as g9) "is there an open issue about W1 W2": no match for both words, so search W1 alone and
           answer with links. v27 answered "no" after the first search (v26 retried).
  merged : (as g9) merged pull requests in a window of 51-100, so the list spans 3-4 pages. g9's windows had
           26-45 (2 pages); v27 read 2 of uc3-remix-since's 4 pages.
  mine   : signed in, "my pull requests" phrasings without "author"/"opened": author:@me. v27 searched
           involves:@me for "Which pull requests in REPO are mine?" (that phrasing stays held out).

Training organizations only. Bare-name facts come from g12's cache (data/raw/gen12-repos.json), issue titles
and merge dates are fetched again (data/raw/gen13-repos.json). Writes tasks/github/g13-*.json, the public
plans into scripts/demonstrations.json and the signed-in plans into data/raw/gen13-plans.json (record those
with --plans data/raw/gen13-plans.json, as gen10's).
"""
import argparse
import json
import random
import re
from collections import Counter
from datetime import date, timedelta

from generate_g9_tasks import COMPANIONS, issue_count
from generate_g12_tasks import ABOUT, HERE, LIST, NOUN, OPEN, WHEN, result, tab_url
from generate_generic_tasks import GH
from generate_session_tasks import GROUP, REPO, STARTS, pr_steps
from generate_tasks import EVAL_ORGS, ORGS, ROOT
from generate_usecase_tasks import facts, tokens

CACHE = ROOT / "data/raw/gen13-repos.json"
MINE = ["Show me my pull requests in {repo}.", "Which PRs in {repo} belong to me?", "List my PRs in {repo}.",
        "What pull requests of mine are in {repo}?", "Find my own pull requests in {repo}.",
        "Which of the pull requests in {repo} are my own?", "Get my PRs from {repo}.",
        "Do I have any pull requests in {repo}?", "my pull requests in {repo}", "Count my pull requests in {repo}."]


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    base = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    data = {org: [facts(r["full"]) for r in base[org]] for org in ORGS}
    CACHE.write_text(json.dumps(data, indent=1) + "\n")
    return data


def generate(repos, bare, rng, today, existing):
    tasks, plans, signed, count = {}, {}, {}, Counter()

    def add(family, org, instruction, start, steps, kind=None, plan_to=None, **check):
        if (instruction, start) in existing:
            return
        existing.add((instruction, start))
        count[(org, family)] += 1
        name = f"g13-{org}-{family}-{count[(org, family)]}"
        typed = {"record_type": kind} if kind else {}
        tasks[name] = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org, **typed, **check}
        (plans if plan_to is None else plan_to)[name] = {"steps": steps, **typed}

    def ask(repo, kind):
        text = rng.choice(LIST).format(when=rng.choice(WHEN[kind]), noun=NOUN[kind], repo=repo)
        return text[0].upper() + text[1:] if rng.random() < 0.5 else text

    def bare_task(org, repo, family, where):
        name = repo["full"].split("/")[1]
        options = [k for k in ("commit", "issue", "pull_request", "release") if repo[k] >= 2]
        choice = rng.choice(["list", "list", "answer", "open", "about"] if repo["about"] else ["list", "list", "answer", "open"])
        if choice == "about":
            text = rng.choice(ABOUT).format(repo=name)
            steps = [{"op": "finish", "evidence": ["# About", repo["about"]], "answer": f"{repo['full']}: {repo['about']} ({GH}/{repo['full']})"}]
            kind, check = None, {"expected_answer": [repo["about"], f"{GH}/{repo['full']}"]}
        elif choice == "open":
            k = rng.choice(list(NOUN))
            text = rng.choice(OPEN).format(noun=NOUN[k], repo=name)
            steps = [{"op": "click", "target": {"url": tab_url(repo, k)}}, {"op": "finish"}]
            kind, check = (k if rng.random() < 0.5 else None), {"expected_url": tab_url(repo, k) + r"(\?.*)?"}
        else:
            k = "commit" if choice == "answer" or not options else rng.choice(options + ["commit"])
            typed = choice == "list"
            more, check = result(repo, k, typed)
            text, steps, kind = ask(name, k), [{"op": "click", "target": {"url": tab_url(repo, k)}}] + more, k if typed else None
        if where == "hidden":
            end = re.search(r"[.?]?$", text).start()
            text = text[:end] + rng.choice(HERE) + text[end:]
        find = {"op": "open_repo", "repo": repo["full"], **({"missing": "org"} if where == "hidden" else {})}
        add(family, org, text, f"{GH}/{org}", [find] + steps, kind, **check)

    for org in ORGS:
        for repo in bare[org]["home"]:          # every repository the organization's page links, twice
            for _ in range(2):
                bare_task(org, repo, "home", "home")
        for repo in bare[org]["hidden"]:        # every one it does not show, three times
            for _ in range(3):
                bare_task(org, repo, "hidden", "hidden")

        retries = 0
        for repo in rng.sample(repos[org], len(repos[org])):
            if retries >= 3:
                break
            full = repo["full"]
            counts = Counter(t for title in repo["titles"] for t in tokens(title))
            words = [w for w, n in counts.items() if 1 <= n <= 6]
            for w1 in rng.sample(words, min(3, len(words))):
                w2 = rng.choice([c for c in COMPANIONS if c != w1])
                try:
                    if issue_count(full, f"{w1} {w2}") or not issue_count(full, w1):
                        continue
                except RuntimeError:  # a repository renamed or moved since the list was cached
                    break
                instruction = rng.choice([
                    f"Is there an open issue about {w1} {w2} in {full}? Link it.",
                    f"Has anyone reported {w1} {w2} problems in {full}? Link up to 3 open issues.",
                    f"Find open issues in {full} about {w1} {w2} and link them.",
                    f"Is there an open {full.split('/')[1]} issue about {w1} {w2}? Link it.",
                    f"Look for an open issue on {w1} {w2} in {full} and link it."])
                start = rng.choice([f"{GH}/{full}/issues", f"{GH}/{full}"])
                go = [] if start.endswith("/issues") else [{"op": "click", "target": {"url": rf"{GH}/{re.escape(full)}/issues"}}]
                add("retry", org, instruction, start, go + [
                    {"op": "fill", "target": {"name": "^Search issues$"}, "text": f"is:issue state:open {w1} {w2}", "submit": True},
                    {"op": "expect", "pattern": r'link "Open \(0\)"'},
                    {"op": "fill", "target": {"name": "^Search issues$"}, "text": f"is:issue state:open {w1}", "submit": True},
                    {"op": "finish", "answer_from": r'link "Open \(([\d,.]+k?)\)"',
                     "links": {"target": {"url": rf"{GH}/{full}/issues/\d+"}, "max": 3},
                     "answer_template": f'No open issue matches "{w1} {w2}"; searching "{w1}" alone, {{0}} open issues match. {{items}}'}],
                    expected_issue_search={"repo": full, "query": w1, "max": 3})
                retries += 1
                break

        merged = 0
        for repo in rng.sample(repos[org], len(repos[org])):
            full, dates = repo["full"], repo["merged"]
            if merged >= 2:
                break
            for d in (7, 10, 14, 21, 30, 45, 60, 90, 120):
                since = (today - timedelta(days=d)).isoformat()
                n = sum(m >= since for m in dates)
                if 51 <= n <= 95 and (len(dates) < 100 or dates[0] < since):
                    explicit = rng.random() < 0.5
                    query = f"merged:>={since}" if explicit else f"merged:>=@today-{d}d"
                    window = f"since {since}" if explicit else f"in the last {d} days"
                    add("merged", org, rng.choice([
                        f"Which pull requests were merged into {full} {window}?",
                        f"How many pull requests were merged into {full} {window}? List them.",
                        f"List every pull request merged in {full} {window}.",
                        f"List the pull requests merged into {full} {window}."]),
                        rng.choice([f"{GH}/{full}/pulls", f"{GH}/{full}"]), [
                        {"op": "click", "target": {"url": rf"{GH}/{re.escape(full)}/pulls"}, "if_here": True},
                        {"op": "fill", "target": {"name": "^Search pull requests$"}, "text": f"is:pr is:merged {query}", "submit": True},
                        {"op": "extract", "target": {"url": rf"{GH}/{full}/pull/\d+"}, "state": "merged", "pages": 4},
                        {"op": "finish", "from_records": True,
                         "answer_template": "{n} pull requests were merged into " + f"{full} {window}.",
                         "none_if": r"# 0 results", "none_answer": f"None: no pull request was merged into {full} {window}."}],
                        "pull_request", expected_merged={"repo": full, **({"since": since} if explicit else {"days": d})})
                    merged += 1
                    break

    for i, phrasing in enumerate(MINE):
        add("mine", GROUP, phrasing.format(repo=REPO), rng.choice(STARTS),
            pr_steps("author:@me", "you opened"), "pull_request", plan_to=signed,
            needs_session=True, expected_pr_search={"repo": REPO, "query": "author:@me"})
    # the "/pulls" click is only for plans starting on the repository page
    for name, plan in plans.items():
        start = tasks[name]["start_url"]
        plan["steps"] = [s for s in plan["steps"] if not (s.get("if_here") and start.endswith("/pulls"))]
        for s in plan["steps"]:
            s.pop("if_here", None)
    return tasks, plans, signed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=28)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    target = ROOT / "tasks/github"
    existing = {(t.get("instruction"), t.get("start_url")) for p in target.glob("*.json") if not p.name.startswith("g13-")
                for t in [json.loads(p.read_text())]}
    bare = json.loads((ROOT / "data/raw/gen12-repos.json").read_text())
    tasks, plans, signed = generate(fetch(args.refresh), bare, random.Random(args.seed), date.today(), existing)
    for old in target.glob("g13-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g13-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    (ROOT / "data/raw/gen13-plans.json").write_text(json.dumps(signed, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks))


if __name__ == "__main__":
    main()
