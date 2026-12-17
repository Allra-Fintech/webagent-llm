"""Generate batch g5: use-case tasks that name a repository without its owner ("werkzeug", "poetry-core").

    python scripts/generate_ownerless_tasks.py [--seed 31] [--refresh]

Why: v19-v20 answered "Is there an open werkzeug issue about multipart parsing?" by guessing
github.com/werkzeug, and v20 guessed pallets/poetry-core. Every phase-1/2 demo named OWNER/REPO, so the
model never learned to find the owner. Here the first steps are GitHub's repository search
(/search?q=NAME&type=repositories) and a click on the result, then the usual plan:

  UC1 : search → repository → Issues tab → "is:issue state:open WORD" → answer with links
  UC2 : search → repository → releases/latest → answer "TAG (URL). Changes: …"
  UC4 : for each repository: search → repository (→ releases/latest) → note; answer from the notes

A task that starts on the owner's own page clicks the repository's link there when the page shows it
(2026-12-17: v26 searched all of GitHub for a name that was on the page, and opened someone else's repository).

Only repositories whose name GitHub's search ranks first are used (else the bare name is ambiguous);
the check is cached in data/raw/gen5-names.json. Repository facts come from the g3b/g4 caches.
Writes tasks/github/g5-*.json and replaces the g5-* plans in scripts/demonstrations.json.
"""
import argparse
import json
import random
import time
from collections import Counter
from urllib.parse import quote

from generate_generic_tasks import GH, gh
from generate_phase2_tasks import FACT_SETS, PHRASE, UC4, join, note_step
from generate_tasks import EVAL_ORGS, ORGS, ROOT
from generate_usecase_tasks import tokens

CACHE = ROOT / "data/raw/gen5-names.json"
UC1 = ["Is there an open {name} issue about {word}? Link it.",
       "Has anyone reported {word} problems in {name}? Link up to 3 open issues.",
       "Search {name}'s open issues for {word} and link the first 3.",
       "Is {word} a known bug in {name}? Link the open issues."]
UC2 = ["What changed in the latest {name} release?", "Summarize the newest {name} release.",
       "I'm upgrading {name}. What is in its latest release? Link it.", "What's new in the most recent {name} release?"]
RELEASE_FROM = r'\[\w+\] link "([^"]+)" (https://github\.com/{full}/releases/tag/\S+)\n# '


def ranked_first(full):
    """Is OWNER/NAME GitHub's best repository match for NAME?"""
    name = full.split("/")[1]
    time.sleep(2.2)  # search API: 30 requests a minute
    found = gh(f"search/repositories?q={quote(name)}&per_page=3") or {}
    items = found.get("items") or []
    return bool(items) and items[0]["full_name"].lower() == full.lower()


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    base = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    data = {org: {r["full"]: ranked_first(r["full"]) for r in base[org]} for org in ORGS}
    CACHE.write_text(json.dumps(data, indent=1) + "\n")
    return data


def find(full):
    """Steps that reach a repository from its bare name."""
    name = full.split("/")[1]
    return [{"op": "navigate", "url": f"{GH}/search?q={quote(name)}&type=repositories"},
            {"op": "click", "target": {"url": rf"https://github\.com/{full.replace('.', chr(92) + '.')}"}}]


def generate(first, rng):
    base = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    rel = {r["full"]: r for org in ORGS for r in json.loads((ROOT / "data/raw/gen4-repos.json").read_text())[org]}
    tasks, plans, used = {}, {}, Counter()

    def add(kind, org, instruction, start, steps, **check):
        used[(org, kind)] += 1
        if start == f"{GH}/{org}":  # look at the owner's page before searching
            full = next(r["full"] for r in base[org] if steps[:2] == find(r["full"]))
            steps = [{"op": "open_repo", "repo": full, "missing": "github"}] + steps[2:]
        name = f"g5-{org}-{kind}-{used[(org, kind)]}"
        tasks[name] = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org, **check}
        plans[name] = {"steps": steps}

    def elsewhere(org):
        other = rng.choice([o for o in ORGS if o != org])
        return rng.choice([GH, f"{GH}/{other}", f"{GH}/{org}"])

    for org in ORGS:
        repos = [r for r in base[org] if first[org].get(r["full"]) and not rel[r["full"]]["archived"]]
        rng.shuffle(repos)
        for repo in repos[:3]:
            full, name = repo["full"], repo["full"].split("/")[1]
            words = sorted({w for t in repo["titles"] for w in tokens(t)} - {name.lower()})
            if rel[full]["has_issues"] and words:
                word = rng.choice(words)
                add("bug", org, rng.choice(UC1).format(name=name, word=word), elsewhere(org), find(full) + [
                    {"op": "click", "target": {"url": rf"{GH}/{full}/issues"}},
                    {"op": "fill", "target": {"name": "^Search issues$"}, "text": f"is:issue state:open {word}", "submit": True},
                    {"op": "finish", "answer_from": r'link "Open \(([\d,.]+k?)\)"',
                     "links": {"target": {"url": rf"{GH}/{full}/issues/\d+"}, "max": 3},
                     "answer_template": "Yes, {0} open issues match. {items}",
                     "none_if": r'link "Open \(0\)"', "none_answer": f"No, no open issue in {full} matches {word}."}],
                    expected_issue_search={"repo": full, "query": word, "max": 3})
            if rel[full]["release"]:
                add("release", org, rng.choice(UC2).format(name=name), elsewhere(org), find(full) + [
                    {"op": "navigate", "url": f"{GH}/{full}/releases/latest"},
                    {"op": "finish", "release_notes": 5, "answer_template": "{0} ({1}). Changes: {list}",
                     "answer_from": RELEASE_FROM.format(full=full.replace(".", r"\."))}],
                    expected_release_notes={"repo": full})
        pair = [r["full"] for r in repos[:3] if rel[r["full"]]["has_issues"]][:2]
        if len(pair) == 2:
            options = [f for f in FACT_SETS if "release" not in f or all(rel[x]["release"] for x in pair)]
            fact_set = rng.choice(options)
            steps = []
            for full in pair:
                steps += find(full)
                if "release" in fact_set:
                    steps.append({"op": "navigate", "url": f"{GH}/{full}/releases/latest"})
                steps.append(note_step(full, fact_set))
            steps.append({"op": "finish", "from_notes": True, "answer_template": "{notes}"})
            facts = join([PHRASE[f] for f in fact_set]) if len(fact_set) > 1 else PHRASE[fact_set[0]]
            add("compare", org, rng.choice(UC4).format(repos=join([p.split("/")[1] for p in pair]), facts=facts),
                elsewhere(org), steps, expected_compare={"repos": pair, "facts": fact_set})
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    tasks, plans = generate(fetch(args.refresh), random.Random(args.seed))
    target = ROOT / "tasks/github"
    for old in target.glob("g5-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g5-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks))


if __name__ == "__main__":
    main()
