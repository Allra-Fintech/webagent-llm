"""Generate batch g18 for v36: what v35 got wrong and v34 did not (eval of 2026-12-29).

    python scripts/generate_g18_tasks.py [--seed 36] [--refresh]

  later   : a commit named by part of its title that is not on the first page of the commit list -> look through the
            page, click Older, find it there. A commit list has no search: GitHub ignores ?q= on it (v34 and v35 both
            wrote it, v35 then opened an unrelated commit).
  missing : g16's family on fresh pull requests: search, then the result whose title has the words, not the first one.
  pinned  : "what are the current issues?" where pinned issues stand above the list -> the list, not the pinned ones.
  about   : what a repository does -> the About text, which a long page shows in a later window (v35 scrolled past it
            and answered with the language percentages).
  notes   : a release whose notes are a sentence, a link or a heading with one, not a list (v35 answered "# v8.5.5").

Training organizations write tasks/github/g18-*.json and plans; the eval organizations later, about and notes as
tasks/eval/{later,about,notes}-*.json. API facts are cached in data/raw/gen18-facts.json.
"""
import argparse
import json
import random
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from generate_g15_tasks import ABOUT, HERE, NOTES, OPEN, fragment, oneline
from generate_g16_tasks import TAB
from generate_generic_tasks import GH
from generate_tasks import EVAL_ORGS, ORGS, ROOT

CACHE = ROOT / "data/raw/gen18-facts.json"
CAPS = {"later": 6, "missing": 4, "pinned": 6, "about": 6, "notes": 4}
EVAL_CAPS = {"later": 4, "about": 4, "notes": 4}
RELEASE = ["What changed in release {tag} of {full}?", "what's in {tag} of {full}", "Give me the release notes of {full} {tag}."]
REPOS = """query($o:String!){organization(login:$o){repositories(first:50,privacy:PUBLIC,isFork:false,isArchived:false,
 orderBy:{field:STARGAZERS,direction:DESC}){nodes{nameWithOwner description hasIssuesEnabled issues(states:OPEN){totalCount}
 pinnedIssues(first:3){totalCount} latestRelease{tagName} releases(first:15,orderBy:{field:CREATED_AT,direction:DESC}){nodes{tagName description isDraft}}}}}}"""
HISTORY = """query($o:String!,$n:String!){repository(owner:$o,name:$n){defaultBranchRef{name target{... on Commit{history(first:100){nodes{oid
 messageHeadline}}}}} pullRequests(first:100,orderBy:{field:CREATED_AT,direction:DESC}){nodes{number title state}}}}"""


def graphql(query, **variables):
    args = [x for k, v in variables.items() for x in ("-f", f"{k}={v}")]
    for _ in range(3):
        out = subprocess.run(["gh", "api", "graphql", "-f", f"query={query}", *args], capture_output=True, text=True)
        if out.returncode == 0:
            return json.loads(out.stdout)["data"]
    raise RuntimeError(f"graphql {variables}: {out.stderr.strip()}")


def org_facts(org):
    found = []
    for r in graphql(REPOS, o=org)["organization"]["repositories"]["nodes"]:
        name = r["nameWithOwner"].split("/")[1]
        if name.startswith("."):
            continue
        notes = [{"tag": x["tagName"], "body": x["description"]} for x in r["releases"]["nodes"] if not x["isDraft"] and plain_notes(x["description"])]
        found.append({"full": r["nameWithOwner"], "about": oneline(r["description"]), "open": r["issues"]["totalCount"] if r["hasIssuesEnabled"] else 0,
                      "pinned": r["pinnedIssues"]["totalCount"], "latest": (r["latestRelease"] or {}).get("tagName"), "notes": notes[:4]})
    for r in found[:8]:
        owner, name = r["full"].split("/")
        repo = graphql(HISTORY, o=owner, n=name)["repository"]
        branch = repo["defaultBranchRef"]
        if branch:
            r["branch"] = branch["name"]
            r["commits"] = [{"sha": c["oid"], "title": oneline(c["messageHeadline"])} for c in branch["target"]["history"]["nodes"]]
            r["pulls"] = [{"number": p["number"], "title": oneline(p["title"]), "open": p["state"] == "OPEN"} for p in repo["pullRequests"]["nodes"]]
    return found


def plain_notes(body):
    """Notes in words, short and without a list: at least four words that are not a heading or a URL."""
    text = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    if len(oneline(text)) > 350 or re.search(r"^\s*([-*+]|\d+[.)]) |^\||```|<\w", text, re.M):
        return False
    words = " ".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    return len(re.sub(r"https?://\S+", "", words).split()) >= 4 or "Full Changelog" in words


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    names = [*ORGS, *sorted(EVAL_ORGS)]
    with ThreadPoolExecutor(8) as pool:
        data = dict(zip(names, pool.map(org_facts, names)))
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def family_tasks(repo, rng):
    """Yield (family, instruction, start, steps, check) for one repository."""
    full, home = repo["full"], f"{GH}/{repo['full']}"
    org, name, code = *full.split("/"), re.escape(home)
    commits = repo.get("commits", [])
    if len(commits) >= 60:
        titles = [c["title"] for c in commits]
        start = f"{home}/commits/{repo['branch']}/"
        # 35 a page; new commits push items down, so stay clear of the page's edges.
        pool = [(c, f) for c in commits[38:62] for f in [fragment(rng, c["title"], titles)] if f and "…" not in c["title"] and titles.count(c["title"]) == 1]
        for commit, words in rng.sample(pool, min(2, len(pool))):
            url = f"{code}/commit/{commit['sha']}"
            yield "later", rng.choice(OPEN["commit"]).format(words), start, [
                {"op": "scan"}, {"op": "click", "target": {"url": rf"{code}/commits/.*[?&]after=.*", "role": "link"}},
                {"op": "click", "target": {"url": url, "role": "link"}}, {"op": "finish"}], {"expected_url": url}
    pulls = repo.get("pulls", [])
    shown = {p["number"] for p in [p for p in pulls if p["open"]][:25]}
    pool = [(p, f) for p in pulls if p["number"] not in shown for f in [fragment(rng, p["title"], [x["title"] for x in pulls])] if f]
    for item, words in rng.sample(pool, min(1, len(pool))) if shown else []:
        url = re.escape(f"{home}/pull/{item['number']}")
        yield "missing", rng.choice(OPEN["pull"]).format(words), f"{home}/pulls", [
            {"op": "scan"}, {"op": "navigate", "url": f"{home}/pulls?q={quote('is:pr ' + words)}"},
            {"op": "click", "target": {"url": url, "role": "link"}}, {"op": "finish"}], {"expected_url": url}
    if repo["pinned"] and repo["open"] >= 4:
        for start in [f"{home}/actions", home, f"{home}/pulls", f"{home}/releases"]:
            go = {"op": "navigate", "url": f"{home}/issues"} if start.endswith("/actions") else \
                {"op": "click", "target": {"url": re.escape(f"{home}/issues"), "name": "^Issues"}}
            yield "pinned", rng.choice(TAB["issue"]), start, [
                go, {"op": "finish", "links": {"target": {"url": rf"{code}/issues/\d+", "role": "link", "name": r"^(?!View )(.*\w{2}.* |.*[^\d\s]{4})"}, "max": 3},
                     "answer_template": f"Open issues in {full}: {{items}}."}], {"expected_open_list": {"repo": full, "kind": "issue", "max": 3}}
    if len(repo["about"]) >= 15:
        ask = rng.choice(ABOUT).format(name)
        if ask.lower().startswith("what"):
            ask = ask.rstrip("?") + rng.choice(HERE) + "?"
        yield "about", ask, rng.choice([f"{GH}/{org}", f"{GH}/orgs/{org}/repositories"]), [
            {"op": "open_repo", "repo": full, "missing": "org"},
            {"op": "finish", "evidence": ["# About", repo["about"]], "answer": f"{full}: {repo['about']} ({home})"}], \
            {"expected_answer": [repo["about"], home]}
    for note in rng.sample(repo["notes"], min(2, len(repo["notes"]))):
        url = f"{home}/releases/tag/{quote(note['tag'], safe='@')}"
        latest = note["tag"] == repo["latest"]
        text = rng.choice(NOTES).format(full) if latest else rng.choice(RELEASE).format(tag=note["tag"], full=full)
        yield "notes", text, rng.choice([home, f"{GH}/{org}"]), [
            {"op": "navigate", "url": f"{home}/releases/latest" if latest else url},
            {"op": "finish", "release_notes": 5, "answer": "", "answer_template": f"{note['tag']} ({url}). Changes: {{list}}"}], \
            {"expected_answer": [note["tag"], url, note_words(note["body"])]}


def note_words(body):
    """The first words of the notes that the page shows as they are written (no Markdown), to check the answer by."""
    if "Full Changelog" in body.split("\n")[0]:
        return "Full Changelog"
    lines = [l.strip() for l in body.splitlines() if l.strip() and not l.lstrip().startswith("#")]
    plain = [re.split(r"[*_`\[\]()<>]|https?:", l)[0].strip() for l in lines]
    return " ".join(next((p for p in plain if len(p.split()) >= 2), "").split()[:5])


def collect(data, orgs, caps, rng, existing):
    for org in orgs:
        made = [t for repo in data[org] for t in family_tasks(repo, rng)]
        rng.shuffle(made)
        count = Counter()
        for family, text, start, steps, check in made:
            if count[family] >= caps.get(family, 0) or (text, start) in existing or not all(check.get("expected_answer", [1])):
                continue
            existing.add((text, start))
            count[family] += 1
            yield org, family, count[family], text, start, steps, check


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=36)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    target = ROOT / "tasks/github"
    existing = {(t.get("instruction"), t.get("start_url")) for p in target.glob("*.json") if not p.name.startswith("g18-")
                for t in [json.loads(p.read_text())]}
    data = fetch(args.refresh)
    tasks, plans = {}, {}
    for org, family, n, text, start, steps, check in collect(data, ORGS, CAPS, random.Random(args.seed), existing):
        name = f"g18-{org}-{family}-{n}"
        tasks[name] = {"instruction": text, "start_url": start, "domains": ["github.com"], "group": org, **check}
        plans[name] = {"steps": steps}
    for old in target.glob("g18-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    kept = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g18-")}
    path.write_text(json.dumps({**kept, **plans}, indent=1, ensure_ascii=False) + "\n")
    rng, count = random.Random(args.seed + 1), Counter()
    made = list(collect(data, sorted(EVAL_ORGS), {k: 2 for k in EVAL_CAPS}, rng, set()))
    rng.shuffle(made)
    for org, family, _, text, start, steps, check in made:
        if count[family] < EVAL_CAPS[family]:
            count[family] += 1
            task = {"purpose": f"g18 {family}", "instruction": text, "start_url": start, "domains": ["github.com"], "group": "eval", **check}
            (ROOT / "tasks/eval" / f"{family}-{count[family]}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", dict(Counter(n.rsplit("-", 2)[-2] for n in tasks)), "| eval", dict(count))


if __name__ == "__main__":
    main()
