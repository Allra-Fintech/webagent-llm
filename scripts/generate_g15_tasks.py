"""Generate batch g15 for v32: what v31 got wrong by hand on 2026-12-23 (scripts/review_interactive.py).

    python scripts/generate_g15_tasks.py [--seed 32] [--refresh]

  home      : "go back to main page" on any GitHub page -> navigate to https://github.com/ (v31 clicked the Code tab).
  up        : the contrast: "back to the main page of this repo" -> click the Code tab.
  last      : "what's last commit about?" on a commit list -> click the newest commit -> say what it is. A branch's
              list is newest first, a pull request's is OLDEST first: there the last commit is the bottom one.
              (v31 answered "This pull request has 6 commits".)
  prcommits : "extract the commits in the PR" on a pull request -> click its Commits tab -> answer with every commit
              (the default record type, repository, cannot hold commits; v31's extract was rejected).
  page      : "what's current page about?" on a repository, pull request, issue, issue list or commit list.
  named     : an issue, pull request or commit named by part of its title, on a page that lists it, also in a later
              window -> scroll to it and click it, no search (v31 scrolled in 1 of 18 probes).
  missing   : an issue the open list does not show -> look through the page, then search the same repository.
  about     : what a repository does, where the README says it in other words than the About text to quote.
  notes     : the latest release where the notes are a sentence or a link, not a list (uc2-react-router).

Training organizations write tasks/github/g15-*.json and plans; the eval organizations the same families as
tasks/eval/{home,up,last,prcommits,what,named,missing}-*.json without plans. API facts are cached in
data/raw/gen15-facts.json. The signed-in dashboard cannot be recorded (webagent.data.SIGNED_IN_REPOS).
"""
import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from generate_generic_tasks import GH, gh
from generate_tasks import EVAL_ORGS, ORGS, ROOT

CACHE = ROOT / "data/raw/gen15-facts.json"
EVAL_REPOS = ["pallets/flask", "pallets/click", "python-poetry/poetry", "vitejs/vite", "excalidraw/excalidraw",
              "remix-run/react-router"]
HOME = ["go back to main page", "Go to the GitHub home page.", "go home", "Take me back to the main page.", "back to github main page",
        "Open the GitHub homepage.", "return to the home page", "go to main page", "Go back to github.com.", "back to home"]
UP = ["go back to the repo", "Back to the repository's main page.", "go to this repo's main page", "Open the main page of this repository.",
      "return to the repository", "take me back to the repo page"]
LAST = ["what's last commit about?", "What is the latest commit about?", "what does the last commit do", "Explain the most recent commit.",
        "Tell me about the last commit.", "what was the newest commit?", "what changed in the last commit?"]
PR_COMMITS = ["extract the commits in the PR", "List the commits of this pull request.", "show me the commits in this PR",
              "What commits are in this PR?", "give me all commits of this pull request", "get the commits in the current PR"]
PAGE = ["what's current page about?", "What is this page about?", "what am I looking at?", "Summarize the current page.",
        "what's this page", "Tell me about this page.", "describe the current page"]
OPEN = {"issue": ['open the issue "{}"', "Open the issue about {}.", "go to the {} issue", 'Take me to the issue "{}".'],
        "pull": ['open the PR "{}"', "Open the pull request about {}.", "go to the {} PR", 'Take me to the pull request "{}".'],
        "commit": ['open the commit "{}"', "Open the commit about {}.", "go to the {} commit", 'Show me the commit "{}".']}
ABOUT = ["what does {} do?", "What is {} for?", "check the {} repo and tell me what it is", "what's {} about"]
HERE = ["", "", " in this organization", " (it is in this org)"]
NOTES = ["What changed in the latest release of {}?", "what's new in the latest {} release", "Give me the latest release notes of {}."]
CONVENTIONAL = re.compile(r"^\w+(\([^)]*\))?!?: *")
STOP = set("a an and are as at be by can can't do does for from has have in into is it its no not of on or so than that the "
           "their then there this to was were when where which while will with without your you if but add use using via".split())
PLAIN = re.compile(r"[A-Za-z][\w.'/-]*")


def oneline(text):
    return " ".join((text or "").split())


def commit_facts(full, sha):
    c = gh(f"repos/{full}/commits/{sha}")
    return {"sha": c["sha"], "title": oneline(c["commit"]["message"].split("\n")[0]), "parents": len(c["parents"]),
            "files": [f["filename"].rsplit("/", 1)[-1] for f in c.get("files") or []]}


def repo_facts(full):
    info = gh(f"repos/{full}")
    if not info:
        return None
    issues = [i for i in gh(f"repos/{full}/issues?state=open&per_page=100") or [] if "pull_request" not in i]
    closed = [i for i in gh(f"repos/{full}/issues?state=closed&per_page=40") or [] if "pull_request" not in i]
    pulls = gh(f"repos/{full}/pulls?state=all&per_page=25") or []
    listed = [p for p in gh(f"repos/{full}/pulls?state=open&per_page=25") or []]
    commits = gh(f"repos/{full}/commits?per_page=30") or []
    detailed = []
    for p in pulls:  # pull requests with a few commits
        one = gh(f"repos/{full}/pulls/{p['number']}")
        if one and 2 <= one["commits"] <= 8:
            shas = [c["sha"] for c in gh(f"repos/{full}/pulls/{p['number']}/commits?per_page=20") or []]
            detailed.append({"number": p["number"], "title": oneline(p["title"]), "author": p["user"]["login"],
                             "state": "merged" if one["merged_at"] else one["state"], "shas": shas, "last": commit_facts(full, shas[-1])})
        if len(detailed) == 3:
            break
    readme = gh(f"repos/{full}/releases/latest")
    slim = lambda items: [{"number": i["number"], "title": oneline(i["title"]), "author": i["user"]["login"]} for i in items]
    return {"full": info["full_name"], "branch": info["default_branch"], "about": oneline(info["description"]),
            "issues": slim(issues[:25]), "older": slim(issues[25:]) + slim(closed), "pulls": slim(listed), "prs": detailed,
            "commits": [{"sha": c["sha"], "title": oneline(c["commit"]["message"].split("\n")[0])} for c in commits],
            "newest": commit_facts(full, commits[0]["sha"]) if commits else None,
            "release": {"tag": readme["tag_name"], "body": readme["body"] or ""} if readme and readme.get("tag_name") else None}


def fetch(refresh, rng):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    orgs = json.loads((ROOT / "data/raw/gen-orgs.json").read_text())
    known = {r["full"] for repos in json.loads((ROOT / "data/raw/gen12-repos.json").read_text()).values() for v in repos.values() for r in v}
    wanted = {}
    for org in ORGS:
        live = [r["html_url"].removeprefix(GH + "/") for r in sorted(orgs[org], key=lambda r: -r["stargazers_count"])
                if not r["archived"] and not r["fork"] and not r["name"].startswith(".")]
        fresh = [n for n in live[:30] if n not in known]
        wanted[org] = list(dict.fromkeys(live[:3] + rng.sample(fresh, min(3, len(fresh)))))
    wanted["_eval"] = EVAL_REPOS
    names = [n for v in wanted.values() for n in v]
    with ThreadPoolExecutor(8) as pool:
        facts = dict(zip(names, pool.map(repo_facts, names)))
    data = {org: [facts[n] for n in v if facts[n]] for org, v in wanted.items()}
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def fragment(rng, title, others):
    """How a person would name a title: all of it when short, or 3-6 consecutive words that do not start or end
    on a word like "of"; no other title on the page has them. None when there is none."""
    whole = CONVENTIONAL.sub("", title).strip().rstrip(".")
    words = whole.split()
    if 3 <= len(words) <= 9 and '"' not in whole and "`" not in whole and "(#" not in whole and rng.random() < 0.4 \
            and not any(whole.lower() in o.lower() for o in others if o != title):
        return whole
    spans = [" ".join(words[i:i + n]) for n in (5, 4, 6, 3) for i in range(len(words) - n + 1)]
    good = [s for s in spans if all(PLAIN.fullmatch(w) for w in s.split()) and s in title
            and s.split()[0].lower() not in STOP and s.split()[-1].lower() not in STOP and not s.endswith(".")
            and not any(s.lower() in o.lower() for o in others if o != title)]
    return rng.choice(good[:4]) if good else None


def commit_step(full, commit):
    """Finish on a commit page (demonstrate.commit_answer), and the check of its answer."""
    return {"op": "finish", "commit": {"title": commit["title"], "files": commit["files"]},
            "answer_template": "{commit}"}, {"expected_commit": {"repo": full, "sha": commit["sha"]}}


def family_tasks(repo, rng, spread):
    """Yield (family, instruction, start, steps, check) for one repository. ``spread`` picks varied starts."""
    full = repo["full"]
    home, code = f"{GH}/{full}", re.escape(f"{GH}/{full}")
    pr = rng.choice(repo["prs"]) if repo["prs"] else None
    places = [home, f"{home}/commits/{repo['branch']}/", f"{home}/issues", f"{home}/pulls", f"{GH}/{full.split('/')[0]}"] \
        + ([f"{home}/pull/{pr['number']}", f"{home}/pull/{pr['number']}/commits"] if pr else [])
    for start in rng.sample(places, spread):
        yield "home", rng.choice(HOME), start, [{"op": "navigate", "url": GH + "/"}, {"op": "finish"}], {"expected_url": r"https://github\.com/?"}
    inner = [p for p in places if p.startswith(home + "/")]
    yield "up", rng.choice(UP), rng.choice(inner), [{"op": "click", "target": {"url": code, "name": "^Code$"}}, {"op": "finish"}], {"expected_url": code}

    new = repo["newest"]
    if new and 1 <= len(new["files"]) <= 20 and new["parents"] == 1:
        step, check = commit_step(full, new)
        yield "last", rng.choice(LAST), f"{home}/commits/{repo['branch']}/", [
            {"op": "click", "target": {"url": rf"{code}/commit/{new['sha']}", "role": "link"}}, step], check
    for p in repo["prs"][:2]:
        last, url = p["last"], f"{home}/pull/{p['number']}"
        view = f"{url}/commits/{last['sha']}"
        if 1 <= len(last["files"]) <= 3 and last["parents"] == 1:
            names = ", ".join(dict.fromkeys(last["files"]))
            answer = f'{last["sha"][:7]} "{last["title"]}" ({view}). Files changed: {names}.'
            yield "last", rng.choice(LAST), url + "/commits", [
                {"op": "click", "target": {"url": re.escape(view), "role": "link"}},
                {"op": "finish", "answer": answer, "evidence": [last["title"][:40], f"commit {last['sha']}", last["files"][0]]}], \
                {"expected_answer": [last["sha"][:7], last["title"], view]}
        yield "prcommits", rng.choice(PR_COMMITS), url, [
            {"op": "click", "target": {"url": re.escape(url) + "/commits"}},
            {"op": "finish", "commits": {"target": {"url": re.escape(url) + "/commits/[0-9a-f]{40}"}, "max": len(p["shas"])},
             "answer_template": f"This pull request has {len(p['shas'])} commits: {{commits}}"}], \
            {"expected_answer": [f"{len(p['shas'])} commits"] + [f"{url}/commits/{s}" for s in p["shas"]]}

    ask = lambda: rng.choice(PAGE)
    if repo["about"]:
        yield "page", ask(), home, [{"op": "finish", "evidence": ["# About", repo["about"]], "answer": f"{full}: {repo['about']} ({home})"}], \
            {"expected_answer": [repo["about"], home]}
        name = full.split("/")[1]
        yield "about", rng.choice(ABOUT).format(name), f"{GH}/orgs/{full.split('/')[0]}/repositories", [
            {"op": "open_repo", "repo": full, "missing": "org"},
            {"op": "finish", "evidence": ["# About", repo["about"]], "answer": f"{full}: {repo['about']} ({home})"}], \
            {"expected_answer": [repo["about"], home]}
    if pr:
        url, state = f"{home}/pull/{pr['number']}", pr["state"]
        yield "page", ask(), url, [{"op": "finish", "evidence": [pr["title"], state], "answer":
              f'Pull request #{pr["number"]} "{pr["title"]}" in {full} by {pr["author"]}, {state} ({url}).'}], \
            {"expected_answer": [pr["title"], url]}
    if repo["issues"]:
        issue = rng.choice(repo["issues"])
        url = f"{home}/issues/{issue['number']}"
        yield "page", ask(), url, [{"op": "finish", "evidence": [issue["title"], issue["author"]], "answer":
              f'Issue #{issue["number"]} "{issue["title"]}" in {full} by {issue["author"]} ({url}).'}], \
            {"expected_answer": [issue["title"], url]}
        yield "page", ask(), f"{home}/issues", [{"op": "finish", "answer_from": r'link "Open \(([\d,.k]+)\)"', "answer_template":
              f"The issue list of {full}: {{0}} open issues ({home}/issues)."}], {"expected_answer": [full, "issue"]}
    if len(repo["commits"]) >= 5:
        yield "page", ask(), f"{home}/commits/{repo['branch']}/", [
            {"op": "finish", "commits": {"target": {"url": rf"{code}/commit/[0-9a-f]{{40}}"}, "max": 1},
             "answer_template": f"The commit history of {full} on branch {repo['branch']}. Latest commit: {{commits}}."}], \
            {"expected_answer": [full, repo["branch"], f"{home}/commit/"]}

    lists = {"issue": (repo["issues"], f"{home}/issues", "issues/{number}"), "pull": (repo["pulls"], f"{home}/pulls", "pull/{number}"),
             "commit": (repo["commits"], f"{home}/commits/{repo['branch']}/", "commit/{sha}")}
    for kind, (items, start, path) in lists.items():
        titles = [i["title"] for i in items]
        pool = [(i, f) for i in items[len(items) // 3:] for f in [fragment(rng, i["title"], titles)] if f]  # lower on the page
        if pool:
            item, words = rng.choice(pool)
            url = re.escape(f"{home}/{path.format(**item)}")
            yield "named", rng.choice(OPEN[kind]).format(words), start, [
                {"op": "click", "target": {"url": url, "role": "link"}}, {"op": "finish"}], {"expected_url": url}
    # Not on the page: only when the page is full (more issues exist), and its words find it.
    pool = [(i, f) for i in repo["older"] for f in [fragment(rng, i["title"], [x["title"] for x in repo["issues"]] + [x["title"] for x in repo["older"]])] if f]
    if pool and len(repo["issues"]) == 25:
        item, words = rng.choice(pool)
        url = re.escape(f"{home}/issues/{item['number']}")
        yield "missing", rng.choice(OPEN["issue"]).format(words), f"{home}/issues", [
            {"op": "scan"}, {"op": "navigate", "url": f"{home}/issues?q={quote('is:issue ' + words)}"},
            {"op": "click", "target": {"url": url, "role": "link"}}, {"op": "finish"}], {"expected_url": url}

    release = repo["release"]
    body = oneline(release["body"]) if release else ""
    if 15 <= len(body) <= 350 and not re.search(r"^\s*([-*]|\d+\.) ", release["body"], re.M):
        yield "notes", rng.choice(NOTES).format(full), rng.choice([home, f"{GH}/{full.split('/')[0]}"]), [
            {"op": "navigate", "url": f"{home}/releases/latest"},
            {"op": "finish", "release_notes": 5, "answer_template": "{0} ({1}). Changes: {list}",
             "answer_from": rf'\[\w+\] link "([^"]+)" ({code}/releases/tag/\S+)\n# '}], {"expected_release_notes": {"repo": full}}


# Most tasks of each family per organization.
CAPS = {"home": 3, "up": 2, "last": 4, "prcommits": 2, "page": 5, "named": 5, "missing": 1, "about": 2, "notes": 1}


def generate(data, rng, existing):
    tasks, plans = {}, {}
    for org in ORGS:
        made = [t for repo in data[org] for t in family_tasks(repo, rng, 2)]
        rng.shuffle(made)
        count = Counter()
        for family, text, start, steps, check in made:
            if count[family] >= CAPS[family] or (text, start) in existing:
                continue
            existing.add((text, start))
            count[family] += 1
            name = f"g15-{org}-{family}-{count[family]}"
            tasks[name] = {"instruction": text, "start_url": start, "domains": ["github.com"], "group": org, **check}
            plans[name] = {"steps": steps}
    return tasks, plans


def generate_eval(data, rng):
    """A few tasks per family on the eval organizations; answers that go stale (a branch's newest commit) are read live."""
    caps = {"home": 3, "up": 2, "last": 5, "prcommits": 3, "page": 6, "named": 6, "missing": 2}
    made = [(repo, t) for repo in data["_eval"] for t in family_tasks(repo, rng, 1)]
    rng.shuffle(made)
    tasks, count, seen = {}, Counter(), set()
    for repo, (family, text, start, steps, check) in made:
        if count[family] >= caps.get(family, 0) or (family, start) in seen:
            continue
        seen.add((family, start))
        count[family] += 1
        if "expected_commit" in check:
            check = {"expected_commit": {"repo": repo["full"], "path": ""}}
        prefix = "what" if family == "page" else family
        tasks[f"{prefix}-{count[family]}"] = {"purpose": f"g15 {family}: {DESCRIBE[family]}", "instruction": text, "start_url": start,
                                              "domains": ["github.com"], "group": "eval", **check}
    return tasks


DESCRIBE = {"home": "back to github.com", "up": "back to the repository page", "last": "open the newest commit and describe it",
            "prcommits": "answer with a pull request's commits", "page": "describe the open page",
            "named": "click an item of the open page named by part of its title", "missing": "not on the page: search the repository"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=32)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS) and {r.split("/")[0] for r in EVAL_REPOS} <= EVAL_ORGS
    target = ROOT / "tasks/github"
    existing = {(t.get("instruction"), t.get("start_url")) for p in target.glob("*.json") if not p.name.startswith("g15-")
                for t in [json.loads(p.read_text())]}
    data = fetch(args.refresh, random.Random(args.seed))
    tasks, plans = generate(data, random.Random(args.seed), existing)
    for old in target.glob("g15-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    kept = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g15-")}
    path.write_text(json.dumps({**kept, **plans}, indent=1, ensure_ascii=False) + "\n")
    evals = generate_eval(data, random.Random(args.seed + 1))
    for name, task in evals.items():
        (ROOT / "tasks/eval" / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", dict(Counter(n.rsplit("-", 2)[-2] for n in tasks)), "|", len(evals), "eval")


if __name__ == "__main__":
    main()
