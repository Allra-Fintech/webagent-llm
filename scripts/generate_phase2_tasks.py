"""Generate phase-2 use-case tasks (docs/use-cases.md) over the training organizations, with step plans
for scripts/demonstrate.py.

    python scripts/generate_phase2_tasks.py [--seed 21] [--refresh]

  UC2 upgrade check : navigate to OWNER/REPO/releases/latest → answer "TAG (URL). Changes: item; item; …"
                      (the first five note items, or the notes' text when they are not a list)
  UC4 comparison    : for each repository open its page (releases/latest when the latest release is asked:
                      it also shows the Issues and Pull requests counts) → note the facts → answer from
                      the notes

Repositories: the six most-starred per training organization (data/raw/gen3-g3b-repos.json); their
release and issue facts are cached in data/raw/gen4-repos.json. Writes tasks/github/g4-*.json and
replaces the g4-* plans in scripts/demonstrations.json. verify_generic.py checks the episodes with
the eval's live judges (expected_release_notes, expected_compare).
"""
import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from generate_generic_tasks import GH, gh
from generate_tasks import EVAL_ORGS, ORGS, ROOT

CACHE = ROOT / "data/raw/gen4-repos.json"
UC2 = ["What changed in the latest release of {full}?", "Summarize the newest {full} release.",
       "I'm upgrading {full}. What is in its latest release? Link it.", "What's new in {full}'s most recent release?",
       "Give me the release notes of the latest {full} release."]
UC4 = ["Compare {repos}: {facts}.", "How do {repos} compare on {facts}?", "For {repos}, give {facts}.",
       "Show {facts} for {repos} side by side."]
PHRASE = {"issues": "open issue count", "pulls": "open pull request count", "stars": "star count", "release": "latest release"}
FACT_SETS = [["issues"], ["pulls"], ["issues", "pulls"], ["stars"], ["stars", "issues"], ["release"],
             ["release", "issues"], ["release", "pulls"], ["release", "issues", "pulls"]]
COUNT = r"([0-9][0-9.,]*k?)"
# a zero count shows no number: link "Pull requests"; the demonstrator notes a missing group as 0


def facts(full):
    repo = gh(f"repos/{full}") or {}
    release = gh(f"repos/{full}/releases/latest")
    return {"full": full, "has_issues": bool(repo.get("has_issues")), "archived": bool(repo.get("archived")),
            "release": release.get("tag_name") if isinstance(release, dict) else None}


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    base = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    data = {org: [facts(r["full"]) for r in base[org]] for org in ORGS}
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def join(names):
    return names[0] + " and " + names[1] if len(names) == 2 else ", ".join(names[:-1]) + " and " + names[-1]


def note_step(full, fact_set):
    """Regex groups in page order (Issues and Pull requests tabs, then Star or the release tag link)."""
    parts, words = [], []
    if "issues" in fact_set:
        parts.append(rf'link "Issues(?: \({COUNT}\))?"')
        words.append("{} open issues")
    if "pulls" in fact_set:
        parts.append(rf'link "Pull requests(?: \({COUNT}\))?"')
        words.append("{} open pull requests")
    if "stars" in fact_set:
        parts.append(rf'link "Star \({COUNT}\)"')
        words.append("{} stars")
    if "release" in fact_set:
        parts.append(rf'\[\w+\] link "([^"]+)" (https://github\.com/{re.escape(full)}/releases/tag/\S+)\n# ')
        words.append("latest release {} ({})")
    return {"op": "note", "answer_from": "(?s)" + ".*?".join(parts), "template": f"{full}: " + ", ".join(words) + "."}


def generate(data, rng):
    tasks, plans, used = {}, {}, Counter()

    def add(kind, org, instruction, start, steps, **check):
        used[(org, kind)] += 1
        name = f"g4-{org}-{kind}-{used[(org, kind)]}"
        tasks[name] = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org, **check}
        plans[name] = {"steps": steps}

    usable = {org: [r for r in data[org] if not r["archived"]] for org in ORGS}
    for org in ORGS:
        released = [r for r in usable[org] if r["release"]]
        for repo in released:
            full = repo["full"]
            for template in rng.sample(UC2, 2):
                start = rng.choice([f"{GH}/{org}", f"{GH}/{full}", f"{GH}/{full}/releases"])
                add("release", org, template.format(full=full), start, [
                    {"op": "navigate", "url": f"{GH}/{full}/releases/latest"},
                    {"op": "finish", "release_notes": 5, "answer_template": "{0} ({1}). Changes: {list}",
                     "answer_from": rf'\[\w+\] link "([^"]+)" (https://github\.com/{re.escape(full)}/releases/tag/\S+)\n# '}],
                    expected_release_notes={"repo": full})
        # UC4: pairs within the organization, plus one across organizations and sometimes three repositories
        candidates = [r for r in usable[org] if r["has_issues"]]
        groups = []
        for _ in range(6):
            if len(candidates) >= 2:
                groups.append(rng.sample(candidates, 3 if rng.random() < 0.2 and len(candidates) >= 3 else 2))
        other = rng.choice([o for o in ORGS if o != org and [r for r in usable[o] if r["has_issues"]]])
        if candidates:
            groups.append([rng.choice(candidates), rng.choice([r for r in usable[other] if r["has_issues"]])])
        for group in groups:
            options = [f for f in FACT_SETS if "release" not in f or all(r["release"] for r in group)]
            fact_set = rng.choice(options)
            fulls = [r["full"] for r in group]
            steps = []
            for full in fulls:
                page = f"{GH}/{full}/releases/latest" if "release" in fact_set else f"{GH}/{full}"
                steps += [{"op": "navigate", "url": page}, note_step(full, fact_set)]
            steps.append({"op": "finish", "from_notes": True, "answer_template": "{notes}"})
            start = rng.choice([f"{GH}/{org}", f"{GH}/{fulls[0]}", GH])
            if start.rstrip("/") == steps[0]["url"].rstrip("/"):
                steps = steps[1:]
            instruction = rng.choice(UC4).format(repos=join(fulls), facts=join([PHRASE[f] for f in fact_set])
                                                 if len(fact_set) > 1 else PHRASE[fact_set[0]])
            add("compare", org, instruction, start, steps, expected_compare={"repos": fulls, "facts": fact_set})
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    tasks, plans = generate(fetch(args.refresh), random.Random(args.seed))
    target = ROOT / "tasks/github"
    for old in target.glob("g4-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g4-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks))


if __name__ == "__main__":
    main()
