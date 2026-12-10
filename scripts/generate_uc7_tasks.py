"""Generate UC7 (regression hunt, docs/use-cases.md) tasks over the training organizations, with step plans
for scripts/demonstrate.py.

    python scripts/generate_uc7_tasks.py [--seed 22] [--refresh]

  file : "Which commit last changed PATH in OWNER/REPO?" → navigate to OWNER/REPO/commits/HEAD/PATH (the
         file's history, newest first) → click the first commit → answer from the commit page
  sha  : "What changed in commit SHA7 of OWNER/REPO?" → navigate to OWNER/REPO/commit/SHA7 → answer

Answer (demonstrate.commit_answer): 'SHA7 "title" by AUTHOR, DATE (URL). N files changed, +A -D: f1, f2 and K more.'

Repositories: the six most-starred per training organization (data/raw/gen3-g3b-repos.json). Files are
picked from recent non-merge commits; the facts are cached in data/raw/gen6-commits.json. The latest commit
of a file can change before recording: verify_generic.py checks the episodes with the eval's live judge
(expected_commit), so stale ones are dropped. Writes tasks/github/g6-*.json and replaces the g6-* plans.
"""
import argparse
import json
import random
import re
from collections import Counter
from urllib.parse import quote

from generate_generic_tasks import GH, gh
from generate_tasks import EVAL_ORGS, ORGS, ROOT

CACHE = ROOT / "data/raw/gen6-commits.json"
FILE = ["Which commit last changed {path} in {full}? What did it change?",
        "What was the most recent change to {path} in {full}?",
        "Who last touched {path} in {full}, and in which commit? Link it.",
        "Find the latest commit that modified {path} in {full} and summarize it.",
        "I think {path} in {full} just broke. What was the last commit to it?"]
SHA = ["What changed in commit {sha} of {full}?", "Summarize commit {sha} in {full}.",
       "Which files did {full} commit {sha} change? Link the commit."]
SIMPLE = re.compile(r"[\w.-]+(?:/[\w.-]+)*")


def commit_facts(full, sha):
    c = gh(f"repos/{full}/commits/{sha}")
    if not c or len(c.get("parents", [])) != 1 or len(c.get("files") or []) >= 300:
        return None
    return {"sha": c["sha"], "title": c["commit"]["message"].split("\n")[0].strip(),
            "files": [f["filename"] for f in c["files"]], "add": c["stats"]["additions"], "del": c["stats"]["deletions"]}


def repo_commits(full, rng):
    """Two files with their latest commits, and one recent commit (for the SHA task)."""
    recent = [c["sha"] for c in gh(f"repos/{full}/commits?per_page=30") or [] if len(c["parents"]) == 1]
    out = {"recent": None, "files": []}
    for sha in rng.sample(recent, min(6, len(recent))):
        facts = commit_facts(full, sha)
        if not facts:
            continue
        if out["recent"] is None:
            out["recent"] = facts
        paths = [p for p in facts["files"] if SIMPLE.fullmatch(p) and p not in [f["path"] for f in out["files"]]]
        if not paths or len(out["files"]) >= 2:
            continue
        path = rng.choice(paths)
        latest = gh(f"repos/{full}/commits?path={quote(path)}&per_page=1")
        if latest and (facts := commit_facts(full, latest[0]["sha"])) and path in facts["files"]:
            out["files"].append({"path": path, "commit": facts})
    return out


def fetch(refresh, rng):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    base = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    data = {org: {r["full"]: repo_commits(r["full"], rng) for r in base[org]} for org in ORGS}
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def basenames(files, first=None):
    names = [f.rsplit("/", 1)[-1] for f in files]
    if first:
        names.remove(first)
        names.insert(0, first)
    return names


def esc(text):
    return text.replace("{", "{{").replace("}", "}}")


def generate(data, rng):
    tasks, plans, used = {}, {}, Counter()

    def add(kind, org, instruction, start, steps, **check):
        used[(org, kind)] += 1
        name = f"g6-{org}-{kind}-{used[(org, kind)]}"
        tasks[name] = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org, **check}
        plans[name] = {"steps": steps}

    for org in ORGS:
        for full, facts in data[org].items():
            for item in facts["files"]:
                path, c = item["path"], item["commit"]
                start = rng.choice([f"{GH}/{org}", f"{GH}/{full}", f"{GH}/{full}/commits"])
                add("file", org, rng.choice(FILE).format(path=path, full=full), start, [
                    {"op": "navigate", "url": f"{GH}/{full}/commits/HEAD/{path}"},
                    {"op": "click", "target": {"url": rf"https://github\.com/{re.escape(full)}/commit/[0-9a-f]{{40}}"}},
                    {"op": "finish", "answer_template": "{commit}",
                     "commit": {"title": esc(c["title"]), "files": basenames(c["files"], path.rsplit("/", 1)[-1])}}],
                    expected_commit={"repo": full, "path": path})
            c = facts["recent"]
            if c:
                short = c["sha"][:7]
                start = rng.choice([f"{GH}/{org}", f"{GH}/{full}"])
                add("sha", org, rng.choice(SHA).format(sha=short, full=full), start, [
                    {"op": "navigate", "url": f"{GH}/{full}/commit/{short}"},
                    {"op": "finish", "answer_template": "{commit}",
                     "commit": {"title": esc(c["title"]), "files": basenames(c["files"])}}],
                    expected_commit={"repo": full, "sha": short})
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=22)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    rng = random.Random(args.seed)
    tasks, plans = generate(fetch(args.refresh, rng), rng)
    target = ROOT / "tasks/github"
    for old in target.glob("g6-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g6-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks))


if __name__ == "__main__":
    main()
