"""Generate batch g16 for v33: what v32 got wrong by hand on 2026-12-24 and in its eval.

    python scripts/generate_g16_tasks.py [--seed 33] [--refresh]

v32 answered every question on an Actions page with the latest three runs (g14 taught only that answer there).

  runs     : "is there any action running now?" (or failed, queued) -> open the run list filtered by that status
             (/actions?query=is:in_progress) -> yes with up to 3 runs, or no. v32 read the heading "179 workflow
             runs" as 179 running.
  tab      : "what's current issue?" / "any open PRs?" on another page of the repository -> its Issues or Pull
             requests tab -> the first 3 open ones. A signed-out Actions page has no tabs: navigate there.
  workflow : "what does the first workflow in the list do?" -> click the workflow -> click its file -> answer with
             triggers, jobs and steps from the file.
  tag      : the latest release's tag from /releases/latest, never from the repository page (v32 took v8.4.0 from the
             newest commit's title). Replaces the g2-*-ask-latest demos, which answered from the repository page.
  missing  : a pull request the open list does not show -> look through the page, then search the pull requests.

Training organizations write tasks/github/g16-*.json and plans; the eval organizations the same families as
tasks/eval/{runs,tab,workflow,tag,missingpr}-*.json. API facts are cached in data/raw/gen16-facts.json.
"""
import argparse
import base64
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from generate_generic_tasks import GH, gh
from generate_g15_tasks import EVAL_REPOS, OPEN, fragment, oneline
from generate_tasks import EVAL_ORGS, ORGS, ROOT
from workflow_facts import parse

CACHE = ROOT / "data/raw/gen16-facts.json"
RUNS = {"in_progress": ["is there any action running now?", "Are any workflows running right now?", "Is anything running in Actions?",
                        "any CI run in progress?", "is a workflow running at the moment", "What is running in GitHub Actions now?",
                        "Which workflow runs are still in progress?"],
        "failure": ["did any action fail?", "Are there failed workflow runs?", "any failed CI runs?", "Which runs failed recently?",
                    "show me the failed actions", "Has any workflow failed lately?"],
        "queued": ["is any run waiting in the queue?", "Are there queued workflow runs?", "any action queued?", "what's queued in Actions?"]}
YES = {"in_progress": "Yes, running now: {runs}.", "failure": "Yes, the latest failed runs: {runs}.", "queued": "Yes, queued: {runs}."}
NONE = {"in_progress": "No, no workflow run is in progress in {}.", "failure": "No, no workflow run has failed in {}.",
        "queued": "No, no workflow run is queued in {}."}
TAB = {"issue": ["what's current issue?", "What are the current issues?", "any open issues?", "what issues are open", "Are there open issues here?",
                 "show me the current issues", "What issues does this repo have?"],
       "pull": ["any open PRs?", "What pull requests are open?", "what are the current PRs", "Are there open pull requests here?",
                "show me the open pull requests", "what PRs does this repo have now?"]}
FIRST = ["what does first workflow in the list do?", "What does the first workflow do?", "explain the first workflow in the list",
         "what is the first workflow for?"]
NAMED = ["what does the {} workflow do?", "What is the {} workflow for?", "Explain the {} workflow.", "tell me what {} workflow does"]
TAG = ["What is the tag of the latest release of {}?", "what's the latest version of {}?", "Which version of {} was released last?",
       "latest release tag of {}", "What is the newest release of {}?"]
EVAL_FIRST = "excalidraw/excalidraw"  # its first listed workflow is a short file
CAPS = {"runs": 8, "tab": 7, "workflow": 6, "tag": 3, "missing": 3}


def workflows(full, branch):
    out = {}
    for w in (gh(f"repos/{full}/actions/workflows?per_page=40") or {}).get("workflows", [])[:25]:
        if w["state"] != "active" or not re.fullmatch(r"\.github/workflows/[\w.-]+\.ya?ml", w["path"]):
            continue
        item = gh(f"repos/{full}/contents/{w['path']}?ref={branch}")
        if not item or item.get("encoding") != "base64":
            continue
        text = base64.b64decode(item["content"]).decode(errors="replace")
        facts = parse(text)
        if facts and len(text) <= 2200 and len(facts["jobs"]) <= 3 and facts["steps"]:  # fits one view
            out[w["path"].rsplit("/", 1)[1]] = {"name": w["name"], **facts}
    return out


def repo_facts(full):
    info = gh(f"repos/{full}")
    if not info:
        return None
    pulls = gh(f"repos/{full}/pulls?state=open&per_page=60") or []
    closed = gh(f"repos/{full}/pulls?state=closed&per_page=40") or []
    latest = gh(f"repos/{full}/releases/latest")
    runs = (gh(f"repos/{full}/actions/runs?per_page=5") or {}).get("workflow_runs", [])
    slim = lambda items: [{"number": i["number"], "title": oneline(i["title"])} for i in items]
    return {"full": info["full_name"], "branch": info["default_branch"], "has_issues": info["has_issues"], "runs": [r["id"] for r in runs],
            "pulls": slim(pulls[:25]), "older": slim(pulls[25:]) + slim(closed), "tag": (latest or {}).get("tag_name"),
            "workflows": workflows(info["full_name"], info["default_branch"]) if runs else {}}


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    wanted = {org: [r["full"] for r in repos] for org, repos in json.loads((ROOT / "data/raw/gen15-facts.json").read_text()).items()}
    wanted["_eval"] = EVAL_REPOS
    names = [n for v in wanted.values() for n in v]
    with ThreadPoolExecutor(12) as pool:
        facts = dict(zip(names, pool.map(repo_facts, names)))
    data = {org: [facts[n] for n in v if facts[n]] for org, v in wanted.items()}
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def workflow_steps(repo, file):
    """Click a workflow's file on its page, then say what the file does."""
    w, blob = repo["workflows"][file], f"{GH}/{repo['full']}/blob/{repo['branch']}/.github/workflows/{file}"
    shown = w["steps"][:6]
    more = f" and {len(w['steps']) - 6} more" if len(w["steps"]) > 6 else ""
    return [{"op": "click", "target": {"url": re.escape(blob), "role": "link"}},
            {"op": "finish", "evidence": w["triggers"] + w["jobs"] + shown,
             "answer": f"{w['name']} ({blob}) runs on {', '.join(w['triggers'])}. Jobs: {', '.join(w['jobs'])}. Steps: {'; '.join(shown)}{more}."}]


def family_tasks(repo, rng):
    """Yield (family, instruction, start, steps, check) for one repository."""
    full = repo["full"]
    home = f"{GH}/{full}"
    actions = f"{home}/actions"
    places = [home, f"{home}/commits/{repo['branch']}/"] + ([f"{home}/pull/{repo['pulls'][0]['number']}"] if repo["pulls"] else []) \
        + ([f"{home}/releases"] if repo["tag"] else []) + ([f"{actions}/runs/{repo['runs'][0]}"] if repo["runs"] else [])
    if repo["runs"]:
        for status in ("in_progress", "in_progress", "failure", "queued"):
            yield "runs", rng.choice(RUNS[status]), rng.choice([actions, actions, rng.choice(places)]), [
                {"op": "navigate", "url": f"{actions}?query={quote('is:' + status)}"},
                {"op": "finish", "runs_max": 3, "answer_template": YES[status], "none_if": "No results matched",
                 "none_answer": NONE[status].format(full)}], {"expected_run_status": {"repo": full, "status": status, "max": 3}}
    # Not "View TITLE": pinned issues above the list, which may be closed (v32 listed poetry's #9136).
    for kind, path, item, label in (("issue", "issues", "issues", "issues"), ("pull", "pulls", "pull", "pull requests")):
        if kind == "issue" and not repo["has_issues"]:
            continue
        url = f"{home}/{path}"
        starts = ([actions] if repo["runs"] else []) + [rng.choice(places)]
        for start in starts:
            if kind == "pull" and "/pull/" in start:
                continue
            go = {"op": "navigate", "url": url} if start == actions else \
                {"op": "click", "target": {"url": re.escape(url), "name": "^Issues" if kind == "issue" else "^Pull requests"}}
            yield "tab", rng.choice(TAB[kind]), start, [
                go, {"op": "finish", "links": {"target": {"url": rf"{re.escape(home)}/{item}/\d+", "role": "link", "name": r"^(?!View )(.*\w{2}.* |.*[^\d\s]{4})"}, "max": 3},
                     "answer_template": f"Open {label} in {full}: {{items}}.", "none_if": r"No (pull requests|issues) matched|No results|link \"Open \(0\)\"",
                     "none_answer": f"{full} has no open {label}."}], {"expected_open_list": {"repo": full, "kind": kind, "max": 3}}
    if repo["workflows"]:
        link = lambda f: re.escape(f"{actions}/workflows/{f}")
        yield "workflow", rng.choice(FIRST), actions, [
            {"op": "first", "target": {"url": re.escape(actions) + "/workflows/.+", "role": "link"},
             "then": {f"{actions}/workflows/{f}": workflow_steps(repo, f) for f in repo["workflows"]}}], {"expected_workflow": {"repo": full}}
        for f in rng.sample(sorted(repo["workflows"]), min(2, len(repo["workflows"]))):
            start = rng.choice([actions, actions, home])
            steps = [{"op": "click", "target": {"url": re.escape(actions), "name": "^Actions$"}}] if start == home else []
            yield "workflow", rng.choice(NAMED).format(repo["workflows"][f]["name"]), start, steps + [
                {"op": "click", "target": {"url": link(f), "role": "link"}}] + workflow_steps(repo, f), {"expected_workflow": {"repo": full, "file": f}}
    if repo["tag"]:
        url = f"{home}/releases/tag/{quote(repo['tag'], safe='@')}"
        yield "tag", rng.choice(TAG).format(full), rng.choice([f"{GH}/{full.split('/')[0]}", home, places[-1]]), [
            {"op": "navigate", "url": f"{home}/releases/latest"},
            {"op": "finish", "evidence": [repo["tag"]], "answer": f"{repo['tag']} ({url})"}], {"expected_latest_tag": {"repo": full}}
    titles = [p["title"] for p in repo["pulls"] + repo["older"]]
    pool = [(p, f) for p in repo["older"] for f in [fragment(rng, p["title"], titles)] if f]
    if pool and repo["pulls"]:
        for item, words in rng.sample(pool, min(2, len(pool))):
            url = re.escape(f"{home}/pull/{item['number']}")
            yield "missing", rng.choice(OPEN["pull"]).format(words), f"{home}/pulls", [
                {"op": "scan"}, {"op": "navigate", "url": f"{home}/pulls?q={quote('is:pr ' + words)}"},
                {"op": "click", "target": {"url": url, "role": "link"}}, {"op": "finish"}], {"expected_url": url}


def generate(data, rng, existing):
    tasks, plans = {}, {}
    for org in ORGS:
        made = [t for repo in data[org] for t in family_tasks(repo, rng)]
        rng.shuffle(made)
        count = Counter()
        for family, text, start, steps, check in made:
            if count[family] >= CAPS[family] or (text, start) in existing:
                continue
            existing.add((text, start))
            count[family] += 1
            name = f"g16-{org}-{family}-{count[family]}"
            tasks[name] = {"instruction": text, "start_url": start, "domains": ["github.com"], "group": org, **check}
            plans[name] = {"steps": steps}
    return tasks, plans


def generate_eval(data, rng):
    caps = {"runs": 8, "tab": 7, "workflow": 5, "tag": 4, "missing": 4}
    made = [t for repo in data["_eval"] for t in family_tasks(repo, rng)]
    rng.shuffle(made)
    tasks, count, seen = {}, Counter(), set()
    for family, text, start, steps, check in made:
        key = (family, start, json.dumps(check) if family != "missing" else "")
        if count[family] >= caps[family] or key in seen:
            continue
        seen.add(key)
        count[family] += 1
        if family == "workflow" and "file" not in check["expected_workflow"]:  # elsewhere the first one may have no file (Copilot)
            start, check = f"{GH}/{EVAL_FIRST}/actions", {"expected_workflow": {"repo": EVAL_FIRST}}
        prefix = "missingpr" if family == "missing" else family
        tasks[f"{prefix}-{count[family]}"] = {"purpose": f"g16 {family}: {DESCRIBE[family]}", "instruction": text, "start_url": start,
                                              "domains": ["github.com"], "group": "eval", **check}
    return tasks


DESCRIBE = {"runs": "is a workflow run in progress, failed or queued?", "tab": "open issues or pull requests, asked on another page",
            "workflow": "what a workflow does, from its file", "tag": "latest release tag, from the releases",
            "missing": "pull request not on the page: search the pull requests"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=33)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS) and {r.split("/")[0] for r in EVAL_REPOS} <= EVAL_ORGS
    target = ROOT / "tasks/github"
    existing = {(t.get("instruction"), t.get("start_url")) for p in target.glob("*.json") if not p.name.startswith("g16-")
                for t in [json.loads(p.read_text())]}
    data = fetch(args.refresh)
    tasks, plans = generate(data, random.Random(args.seed), existing)
    for old in target.glob("g16-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    kept = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g16-")}
    path.write_text(json.dumps({**kept, **plans}, indent=1, ensure_ascii=False) + "\n")
    evals = generate_eval(data, random.Random(args.seed + 1))
    for name, task in evals.items():
        (ROOT / "tasks/eval" / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", dict(Counter(n.rsplit("-", 2)[-2] for n in tasks)), "|", len(evals), "eval", dict(Counter(n.rsplit("-", 1)[0] for n in evals)))


if __name__ == "__main__":
    main()
