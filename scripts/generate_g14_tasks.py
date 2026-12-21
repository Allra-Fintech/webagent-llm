"""Generate batch g14 for v31: questions about the page being shown ("this PR", "current Actions status").

    python scripts/generate_g14_tasks.py [--seed 31] [--refresh]

Manual testing of v30 (2026-12-22, scripts/review_interactive.py) asked about the open page without naming it:
"what does this PR changed?" scrolled the timeline and listed commits, "summarize current github action status"
on a pull request navigated to /settings and made up an answer. The demos so far name their repository.

  files   : on a pull request, "what does this PR change?" -> click "Files changed (N)" -> answer with the count,
            +additions -deletions and every file in the file tree. Pull requests with 1-8 changed files.
  state   : on a pull request, merged? / how many commits? / which base branch? -> answer from the page, no click.
  actions : on a repository or a pull request page, "current GitHub Actions status" -> click the repository's
            Actions tab (shown above the page since outline VERSION 8) -> answer with the latest 3 workflow runs.

Public pages are recorded signed out (GitHub's classic pull request page). The signed-in pull request page
(the new "Overview" layout with Files changed at /changes) is taught on the private repository only
(webagent.data.SIGNED_IN_REPOS): those tasks are named g14-nerdyfactory-* (gitignored: file names are its
content) and their plans go to data/raw/gen14-plans.json (record with --plans data/raw/gen14-plans.json).

Training organizations only; pull request and workflow facts are cached in data/raw/gen14-prs.json.
"""
import argparse
import json
import random
import re
from collections import Counter

from generate_generic_tasks import GH, gh
from generate_session_tasks import GROUP, REPO
from generate_tasks import EVAL_ORGS, ORGS, ROOT

CACHE = ROOT / "data/raw/gen14-prs.json"
FILES = ["What does this PR change?", "What did this pull request change?", "Which files does this PR touch?",
         "what changed in this PR", "Show me the changes in this pull request.", "What files were changed in the current PR?",
         "Summarize what this PR modifies.", "what does this PR changed?", "List the files changed by this pull request.",
         "Which files are modified in this pull request?", "What's in this PR?", "what files did this pr change"]
MERGED = ["Is this PR merged?", "Has this pull request been merged?", "Was this PR merged yet?", "is this pr merged"]
COMMITS = ["How many commits are in this PR?", "How many commits does this pull request have?", "commit count of this PR?"]
BASE = ["Which branch does this PR merge into?", "What's the target branch of this pull request?", "base branch of this PR?"]
ACTIONS = ["Summarize the current GitHub Actions status.", "What's the CI status of this repository?",
           "Are the GitHub Actions workflows passing?", "Show me the latest workflow runs.", "summarize current github action status",
           "How are the Actions runs going here?", "Check the recent CI runs.", "What do the latest GitHub Actions runs say?",
           "is CI green?", "Show the GitHub Actions status for this repo."]
# The changed-files answer: +additions -deletions and the count from the files page (classic "+108 −4" ...
# "Files changed 4", signed in "+167 · -6" ... "Files changed (5)"), the names from its file tree.
DIFF_FROM = r"(?s)\+([\d,]+) (?:· )?[−-]([\d,]+).*?Files changed \(?(\d+)"
DIFF_ANSWER = "This pull request changes {2} file{s} (+{0} −{1}): {diff_files}."


def pr_facts(full, number):
    pr = gh(f"repos/{full}/pulls/{number}")
    files = gh(f"repos/{full}/pulls/{number}/files?per_page=20") or []
    state = "merged" if pr["merged_at"] else pr["state"]
    return {"full": full, "number": number, "state": state, "base": pr["base"]["ref"], "commits": pr["commits"],
            "changed": pr["changed_files"], "files": [f["filename"].rsplit("/", 1)[-1] for f in files]}


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    repos = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    data = {}
    for org in ORGS:
        prs, actions = [], []
        for repo in repos[org]:
            if len(prs) >= 3 and len(actions) >= 2:
                break
            full = repo["full"]
            for p in (gh(f"repos/{full}/pulls?state=all&per_page=8") or [])[:8]:
                if len([x for x in prs if x["full"] == full]) >= 2 or len(prs) >= 3:
                    break
                facts = pr_facts(full, p["number"])
                if 1 <= facts["changed"] <= 8 and len(facts["files"]) == facts["changed"]:
                    prs.append(facts)
            runs = gh(f"repos/{full}/actions/runs?per_page=3") if len(actions) < 2 else None
            if (runs or {}).get("total_count", 0) >= 3:
                actions.append({"full": full, "pull": next((x["number"] for x in prs if x["full"] == full), None)})
        data[org] = {"prs": prs, "actions": actions}
        print(org, len(prs), "pull requests,", len(actions), "repositories with Actions runs")
    own = [p["number"] for p in gh(f"repos/{REPO}/pulls?state=all&per_page=20") or []]
    data["_signed"] = [f for f in (pr_facts(REPO, n) for n in own) if 1 <= f["changed"] <= 8 and len(f["files"]) == f["changed"]]
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def files_plan(pr, files_url):
    return [{"op": "click", "target": {"url": files_url}},
            {"op": "finish", "answer_from": DIFF_FROM, "diff_files": True, "answer_template": DIFF_ANSWER}]


def state_plan(rng, pr):
    kind = rng.choice(["merged", "commits", "base"])
    if kind == "merged":
        text = rng.choice(MERGED)
        answer, word = {"merged": (f"Yes: it was merged into {pr['base']}.", "Merged"),
                        "open": ("No: it is still open.", "Open"),
                        "closed": ("No: it was closed without being merged.", "Closed")}[pr["state"]]
        return text, [{"op": "finish", "answer": answer, "evidence": [word]}], {"expected_answer": [answer.split(":")[0]]}
    if kind == "commits":
        n = pr["commits"]
        return rng.choice(COMMITS), [{"op": "finish", "answer_from": r'Commits \(?(\d+)\)?"',
                                      "answer_template": "This pull request has {0} commit" + ("" if n == 1 else "s") + "."}], \
            {"expected_answer": [f"{n} commit"]}
    return rng.choice(BASE), [{"op": "finish", "answer": f"It merges into {pr['base']}.", "evidence": [f'link "{pr["base"]}"']}], \
        {"expected_answer": [pr["base"]]}


def generate(data, rng, existing):
    tasks, plans, signed, count = {}, {}, {}, Counter()

    def add(family, group, instruction, start, steps, plan_to, **check):
        if (instruction, start) in existing:
            return
        existing.add((instruction, start))
        count[(group, family)] += 1
        name = f"g14-{group}-{family}-{count[(group, family)]}"
        extra = {"needs_session": True} if plan_to is signed else {}
        tasks[name] = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": group, **extra, **check}
        plan_to[name] = {"steps": steps}

    for org in ORGS:
        for pr in data[org]["prs"]:
            url = f"{GH}/{pr['full']}/pull/{pr['number']}"
            for text in rng.sample(FILES, 2):
                add("files", org, text, url, files_plan(pr, re.escape(url) + "/files"), plans,
                    expected_answer=[f"{pr['changed']} file"] + pr["files"])
            text, steps, check = state_plan(rng, pr)
            add("state", org, text, url, steps, plans, **check)
        for repo in data[org]["actions"][:2]:
            full = repo["full"]
            starts = [f"{GH}/{full}"] + ([f"{GH}/{full}/pull/{repo['pull']}"] if repo["pull"] else [])
            for start in starts:
                add("actions", org, rng.choice(ACTIONS), start,
                    [{"op": "click", "target": {"url": rf"{GH}/{re.escape(full)}/actions"}},
                     {"op": "finish", "runs": 3, "answer_template": "Latest GitHub Actions runs: {runs}."}], plans,
                    expected_runs={"repo": full, "count": 3})
    for pr in data["_signed"]:
        url = f"{GH}/{REPO}/pull/{pr['number']}"
        for text in rng.sample(FILES, 2):
            add("files", GROUP, text, url, files_plan(pr, re.escape(url) + "/(files|changes)"), signed,
                expected_answer=[f"{pr['changed']} file"] + pr["files"])
        text, steps, check = state_plan(rng, pr)
        add("state", GROUP, text, url, steps, signed, **check)
    return tasks, plans, signed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    target = ROOT / "tasks/github"
    existing = {(t.get("instruction"), t.get("start_url")) for p in target.glob("*.json") if not p.name.startswith("g14-")
                for t in [json.loads(p.read_text())]}
    tasks, plans, signed = generate(fetch(args.refresh), random.Random(args.seed), existing)
    for old in target.glob("g14-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g14-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    (ROOT / "data/raw/gen14-plans.json").write_text(json.dumps(signed, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks), len(signed), "signed in")


if __name__ == "__main__":
    main()
