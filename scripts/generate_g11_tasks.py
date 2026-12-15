"""Generate g11 demos for v24's UC1 miss (docs/use-cases.md, v24 row).

    python scripts/generate_g11_tasks.py [--seed 26] [--per-org 3]

  home (UC1): "is there an open issue about W in OWNER/REPO" starting on the repository page: click the
              Issues tab, then fill the issue search box. After the click the page keeps its element IDs
              counting, so the search box is e800–e2300, not the e2xx of a page opened at /issues. 418 of
              527 "Search issues" fills in v24's data were e2xx, and v24 wrote e999 for the box e899.

Training organizations only (generate_tasks.ORGS), keywords no earlier batch used on that repository.
Repository facts come from data/raw/gen3-g3b-repos.json (generate_usecase_tasks --batch g3b). Writes
tasks/github/g11-*.json and replaces the g11-* plans in scripts/demonstrations.json.
"""
import argparse
import json
import random
from collections import Counter

from generate_generic_tasks import GH
from generate_tasks import EVAL_ORGS, ORGS, ROOT
from generate_usecase_tasks import UNLIKELY, tokens


def used_words():
    used = set()
    for path in (ROOT / "tasks/github").glob("g*.json"):
        search = json.loads(path.read_text()).get("expected_issue_search")
        if search:
            used.add((search["repo"], search["query"].split()[0]))
    return used


def generate(data, rng, per_org):
    tasks, plans, count = {}, {}, Counter()
    used = used_words()
    for org in ORGS:
        candidates = []
        for repo in data[org]:
            full = repo["full"]
            counts = Counter(t for title in repo["titles"] for t in tokens(title))
            candidates += [(full, w) for w, n in counts.items() if 1 <= n <= 8 and (full, w) not in used]
        picks = rng.sample(candidates, min(per_org, len(candidates)))
        if picks and rng.random() < 0.3:  # sometimes nothing matches
            full = rng.choice(data[org])["full"]
            picks[-1] = (full, rng.choice([w for w in UNLIKELY if (full, w) not in used]))
        for full, word in picks:
            name = full.split("/")[1]
            count[org] += 1
            task_name = f"g11-{org}-home-{count[org]}"
            tasks[task_name] = {
                "instruction": rng.choice([
                    f"Is there an open issue about {word} in {full}? Link it.",
                    f"Has anyone reported a problem with {word} in {full}? Give up to 3 open issues with links.",
                    f"Find open issues mentioning {word} in {full} and link up to 3 of them.",
                    f"Is {word} a known issue in {name}? Link the open issues ({full})."]),
                "start_url": f"{GH}/{full}", "domains": ["github.com"], "group": org,
                "expected_issue_search": {"repo": full, "query": word, "max": 3}}
            plans[task_name] = {"steps": [
                {"op": "click", "target": {"url": rf"{GH}/{full}/issues"}},
                {"op": "fill", "target": {"name": "^Search issues$"}, "text": f"is:issue state:open {word}", "submit": True},
                {"op": "finish", "answer_from": r'link "Open \(([\d,.]+k?)\)"',
                 "links": {"target": {"url": rf"{GH}/{full}/issues/\d+"}, "max": 3},
                 "answer_template": "Yes, {0} open issues match. {items}",
                 "none_if": r'link "Open \(0\)"', "none_answer": f"No, no open issue in {full} matches {word}."}]}
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=26)
    parser.add_argument("--per-org", type=int, default=3)
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    data = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    tasks, plans = generate(data, random.Random(args.seed), args.per_org)
    target = ROOT / "tasks/github"
    for old in target.glob("g11-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g11-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks")


if __name__ == "__main__":
    main()
