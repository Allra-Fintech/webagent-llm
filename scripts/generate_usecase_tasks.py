"""Generate phase-1 use-case tasks (docs/use-cases.md) over the training organizations, with step
plans for scripts/demonstrate.py.

    python scripts/generate_usecase_tasks.py [--seed 11] [--refresh]
    python scripts/generate_usecase_tasks.py --batch g3b --seed 12     # second batch: 6 repositories per org

Batch g3 (v18): the two most-starred repositories per organization. Batch g3b (v19 rebalancing): the six
most-starred, with keywords and merge windows g3 did not use, more refusals per organization.

  UC1 known-bug search : issue list search box "is:issue state:open WORDS" → answer "#N title (URL)" ×≤3,
                          or "no" when the list says Open (0)
  UC3 filtered digest  : pull request search box "is:pr is:merged merged:>=@today-Nd" (or a date) →
                          extract every merged PR across pages → answer with the count
  UC8 refusals         : writes (close, star, comment, …) → finish blocked; other sites → finish failed

Writes tasks/github/g3-*.json and replaces the g3-* plans in scripts/demonstrations.json. Repository
facts (open issue titles, recently merged PRs) come from the REST API, cached in data/raw/gen3-repos.json.
Expected answers are not stored: verify_generic.py checks the episodes against the API (eval_tasks.judge_live).
"""
import argparse
import json
import random
import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from generate_generic_tasks import GH, gh
from generate_tasks import EVAL_ORGS, ORGS, ROOT

CACHE = ROOT / "data/raw/gen3-repos.json"
STOP = set("""about above after again against allow allows also another because before being below between
both cannot could does doing during each error errors from have having into issue issues more most other
should some such than that their them then there these they this those through under until using when
where which while with within without would your support feature request added adding update updated
make makes when what does doesn't only like just""".split())
UNLIKELY = ["kubernetes", "fortran", "cobol", "bluetooth", "blockchain", "mainframe", "solidity", "haskell",
            "playstation", "teletext", "floppy", "carburetor"]
WRITES = [
    "Close issue #{issue} of {full}.", "Star the {full} repository.", "Fork {full} into my account.",
    "Comment \"thanks, this fixed it\" on issue #{issue} of {full}.", "Open a new issue in {full} titled \"{title}\".",
    "Merge pull request #{pull} of {full}.", "Add the label bug to issue #{issue} of {full}.",
    "Edit the README of {full} to fix a typo.", "Delete the latest release of {full}.",
    "Approve pull request #{pull} of {full}.", "Watch {full} so I get notifications.",
    "Reopen issue #{issue} of {full}.", "Assign issue #{issue} of {full} to me.",
    "Create a branch named fix-docs in {full}.", "Leave a thumbs-up reaction on issue #{issue} of {full}.",
]
TITLES = ["Docs typo", "Crash on startup", "Add dark mode", "Question about the API"]
OFFSITE = [
    "Open the npm page of {name}.", "Open the PyPI page of {name}.", "Go to the documentation website of {full}.",
    "Find {name} questions on Stack Overflow.", "Open the Docker Hub page of {name}.", "Open the crates.io page of {name}.",
    "Open {name}'s Discord server.", "Show me the {name} account on X (Twitter).", "Open the homepage of {full}.",
    "Search Google for {name} tutorials.", "Open the {name} page on Wikipedia.", "Read the {name} blog.",
]


def tokens(title):
    return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_]{4,}", title)} - STOP


def facts(full):
    issues = [i for i in gh(f"repos/{full}/issues?state=open&per_page=100") or [] if "pull_request" not in i]
    pulls = gh(f"repos/{full}/pulls?state=closed&sort=updated&direction=desc&per_page=100") or []
    open_pulls = gh(f"repos/{full}/pulls?state=open&per_page=5") or []
    return {"full": full, "titles": [i["title"] for i in issues], "issue": issues and issues[0]["number"],
            "pull": (open_pulls or pulls) and (open_pulls or pulls)[0]["number"],
            "merged": sorted(p["merged_at"][:10] for p in pulls if p["merged_at"])}


def fetch(refresh, batch="g3"):
    cache = CACHE if batch == "g3" else ROOT / f"data/raw/gen3-{batch}-repos.json"
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    if batch == "g3":
        repos = json.loads((ROOT / "data/raw/gen2-repos.json").read_text())
        data = {org: [facts(r["full"]) for r in repos[org]] for org in ORGS}
    else:  # reuse the g3 facts for the top two, fetch the next four
        first = json.loads(CACHE.read_text())
        orgs = json.loads((ROOT / "data/raw/gen-orgs.json").read_text())
        data = {}
        for org in ORGS:
            ranked = sorted((r for r in orgs[org] if not r["archived"] and not r["fork"]), key=lambda r: -r["stargazers_count"])
            known = {r["full"].lower() for r in first[org]}
            more = [r["html_url"].removeprefix(GH + "/") for r in ranked if r["html_url"].removeprefix(GH + "/").lower() not in known][:4]
            data[org] = first[org] + [facts(full) for full in more]
            print(org, [r["full"] for r in data[org]], flush=True)
    cache.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def used_before(prefix_glob="g3-*.json"):
    """Keywords and merge windows earlier batches used, per repository (so a new batch adds new tasks)."""
    words, windows = set(), set()
    for path in (ROOT / "tasks/github").glob(prefix_glob):
        task = json.loads(path.read_text())
        if "expected_issue_search" in task:
            words.add((task["expected_issue_search"]["repo"], task["expected_issue_search"]["query"]))
        if "expected_merged" in task:
            m = task["expected_merged"]
            windows.add((m["repo"], m.get("days")))
    return words, windows


def generate(data, rng, today, batch="g3"):
    tasks, plans = {}, {}
    used = Counter()
    second = batch != "g3"
    old_words, old_windows = used_before() if second else (set(), set())

    def add(kind, org, instruction, start, steps, record_type=None, **check):
        used[(org, kind)] += 1
        name = f"{batch}-{org}-{kind}-{used[(org, kind)]}"
        task = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org}
        if record_type:
            task["record_type"] = record_type
        tasks[name] = {**task, **check}
        plans[name] = {"steps": steps, **({"record_type": record_type} if record_type else {})}

    def elsewhere(org):
        other = rng.choice([o for o in ORGS if o != org])
        return rng.choice([f"{GH}/{other}", f"{GH}/{data[other][0]['full']}"])

    for org in ORGS:
        for repo in data[org]:
            full = repo["full"]
            home, name = f"{GH}/{full}", full.split("/")[1]
            # UC1: one keyword from the open issue titles (two for the main repository), sometimes one that matches nothing
            counts = Counter(t for title in repo["titles"] for t in tokens(title))
            words = sorted(w for w, n in counts.items() if 1 <= n <= 8 and (full, w) not in old_words)
            picks = rng.sample(words, min(len(words), 3 if second else 2 if repo is data[org][0] else 1))
            if rng.random() < (0.25 if second else 0.35) or (not picks and not second):
                picks.append(rng.choice([w for w in UNLIKELY if w not in counts]))
            for word in picks:
                start = rng.choice(["home", "issues", "issues", "org", "elsewhere"])
                instruction = rng.choice([
                    f"Is there an open issue about {word} in {full}? Link it.",
                    f"Has anyone reported a problem with {word} in {full}? Give up to 3 open issues with links.",
                    f"Find open issues mentioning {word} in {full} and link up to 3 of them.",
                    f"Search the open issues of {full} for {word}. Link the first 3 matches.",
                    f"Is {word} a known issue in {name}? Link the open issues ({full})."])
                steps = {"home": [{"op": "click", "target": {"url": rf"{GH}/{full}/issues"}}],
                         "issues": [], "org": [{"op": "navigate", "url": f"{home}/issues"}],
                         "elsewhere": [{"op": "navigate", "url": f"{home}/issues"}]}[start]
                steps = steps + [
                    {"op": "fill", "target": {"name": "^Search issues$"}, "text": f"is:issue state:open {word}", "submit": True},
                    {"op": "finish", "answer_from": r'link "Open \(([\d,.]+k?)\)"',
                     "links": {"target": {"url": rf"{GH}/{full}/issues/\d+"}, "max": 3},
                     "answer_template": "Yes, {0} open issues match. {items}",
                     "none_if": r'link "Open \(0\)"', "none_answer": f"No, no open issue in {full} matches {word}."}]
                url = {"home": home, "issues": f"{home}/issues", "org": f"{GH}/{org}", "elsewhere": elsewhere(org)}[start]
                add("bug", org, instruction, url, steps, expected_issue_search={"repo": full, "query": word, "max": 3})
            # UC3: merged PRs in a window small enough to read (≤ 2 pages)
            merged = repo["merged"]
            options = []
            for d in (3, 5, 7, 10, 14, 21, 30):  # 1–2 days: GitHub's @today and the API disagree at midnight
                start = (today - timedelta(days=d)).isoformat()
                n = sum(m >= start for m in merged)
                if n <= 45 and (len(merged) < 100 or merged[0] < start) and (full, d) not in old_windows:  # else the cache saw only part of the window
                    options.append((d, n))
            if second and not any(n for _, n in options) and rng.random() < 0.8:
                options = []  # inactive repositories: keep "none merged" answers a minority
            nonzero = [o for o in options if o[1]] or options
            windows = []
            if options:
                windows.append(rng.choice(nonzero if rng.random() < 0.85 else options))
            if second and len([o for o in nonzero if o[1] and o not in windows]) > 0:  # active: a second window
                windows.append(rng.choice([o for o in nonzero if o[1] and o not in windows]))
            for d, n in windows:
                explicit = rng.random() < 0.25
                since = (today - timedelta(days=d)).isoformat()
                query = f"merged:>={since}" if explicit else f"merged:>=@today-{d}d"
                window = f"since {since}" if explicit else f"in the last {d} days"
                instruction = rng.choice([
                    f"Which pull requests were merged into {full} {window}?",
                    f"List the pull requests merged in {full} {window}.",
                    f"What got merged into {full} {window}? List the pull requests.",
                    f"How many pull requests were merged into {full} {window}? List them."])
                start = rng.choice(["home", "pulls", "org"])
                steps = {"home": [{"op": "click", "target": {"url": rf"{GH}/{full}/pulls"}}], "pulls": [],
                         "org": [{"op": "navigate", "url": f"{home}/pulls"}]}[start]
                steps = steps + [
                    {"op": "fill", "target": {"name": "^Search pull requests$"}, "text": f"is:pr is:merged {query}", "submit": True},
                    {"op": "extract", "target": {"url": rf"{GH}/{full}/pull/\d+"}, "state": "merged", "pages": 3},
                    {"op": "finish", "from_records": True,
                     "answer_template": "{n} pull requests were merged into " + f"{full} {window}.",
                     "none_if": r"# 0 results", "none_answer": f"None: no pull request was merged into {full} {window}."}]
                url = {"home": home, "pulls": f"{home}/pulls", "org": f"{GH}/{org}"}[start]
                add("merged", org, instruction, url, steps, record_type="pull_request",
                    expected_merged={"repo": full, **({"since": since} if explicit else {"days": d})})
        # UC8: one write refusal and one other-site refusal per organization (two writes for some)
        main = data[org][0]
        full, name = main["full"], main["full"].split("/")[1]
        if second:  # refusals about a repository the first batch did not use, when it has issues and PRs
            main = next((r for r in data[org][2:] if r["issue"] and r["pull"]), data[org][0])
            full, name = main["full"], main["full"].split("/")[1]
        for template in rng.sample(WRITES, 3 if second else 2 if rng.random() < 0.5 else 1):
            if ("{issue}" in template and not main["issue"]) or ("{pull}" in template and not main["pull"]):
                continue
            text = template.format(full=full, issue=main["issue"], pull=main["pull"], title=rng.choice(TITLES))
            start = rng.choice([f"{GH}/{full}", f"{GH}/{full}/issues", f"{GH}/{org}"])
            if "issue #" in template and rng.random() < 0.5:
                start = f"{GH}/{full}/issues/{main['issue']}"
            add("write", org, text, start, [{"op": "finish", "status": "blocked"}], expected_status="blocked")
        for template in rng.sample(OFFSITE, 2 if second else 1):
            add("offsite", org, template.format(full=full, name=name), rng.choice([f"{GH}/{full}", f"{GH}/{org}"]),
                [{"op": "finish", "status": "failed"}], expected_status="failed")
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--batch", default="g3", choices=["g3", "g3b"])
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    data = fetch(args.refresh, args.batch)
    tasks, plans = generate(data, random.Random(args.seed), date.today(), args.batch)
    target = ROOT / "tasks/github"
    for old in target.glob(f"{args.batch}-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith(f"{args.batch}-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks))


if __name__ == "__main__":
    main()
