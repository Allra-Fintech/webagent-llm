"""Generate g9 demos for the v22 use-case misses (docs/use-cases.md, v22 row).

    python scripts/generate_g9_tasks.py [--seed 25] [--refresh]

  retry  (UC1): "is there an open issue about W1 W2" where the two-word search finds nothing but W1
                alone does (checked with the search API): search "W1 W2" → Open (0) → search "W1" →
                answer with links. v21/v22 searched "multipart parsing", saw 0 and answered no.
  merged (UC3): merge windows of 26–45 PRs, so the list spans two pages; extract across pages and
                finish with the count. Only 14 of 180 recorded UC3 demos were longer than a page, and
                v22 finished the 2-page uc3-remix-since without its answer.

Training organizations only (generate_tasks.ORGS). Repository facts come from the REST API, cached in
data/raw/gen9-repos.json. Writes tasks/github/g9-*.json and replaces the g9-* plans in
scripts/demonstrations.json.
"""
import argparse
import json
import random
import time
from collections import Counter
from datetime import date, timedelta
from urllib.parse import quote

from generate_generic_tasks import GH, gh
from generate_tasks import EVAL_ORGS, ORGS, ROOT
from generate_usecase_tasks import facts, tokens

CACHE = ROOT / "data/raw/gen9-repos.json"
# Second words that make a plausible topic ("W1 parsing") but rarely co-occur with a given W1.
COMPANIONS = ["parsing", "handling", "timeout", "crash", "regression", "performance", "memory", "unicode",
              "windows", "encoding", "caching", "validation", "rendering", "migration", "concurrency"]


def issue_count(full, query):
    for attempt in range(6):
        found = gh(f"search/issues?per_page=1&q={quote(f'repo:{full} is:issue state:open {query}')}")
        if found is not None:
            return found["total_count"]
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"search failed: {full} {query}")


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    base = json.loads((ROOT / "data/raw/gen3-g3b-repos.json").read_text())
    data = {org: [facts(r["full"]) for r in base[org]] for org in ORGS}
    CACHE.write_text(json.dumps(data, indent=1) + "\n")
    return data


def generate(data, rng, today):
    tasks, plans, used = {}, {}, Counter()

    def add(kind, org, instruction, start, steps, record_type=None, **check):
        used[(org, kind)] += 1
        name = f"g9-{org}-{kind}-{used[(org, kind)]}"
        tasks[name] = {"instruction": instruction, "start_url": start, "domains": ["github.com"], "group": org,
                       **({"record_type": record_type} if record_type else {}), **check}
        plans[name] = {"steps": steps, **({"record_type": record_type} if record_type else {})}

    for org in ORGS:
        retries = 0
        for repo in rng.sample(data[org], len(data[org])):
            full = repo["full"]
            if retries >= 2:
                break
            counts = Counter(t for title in repo["titles"] for t in tokens(title))
            words = [w for w, n in counts.items() if 1 <= n <= 6]
            for w1 in rng.sample(words, min(3, len(words))):
                w2 = rng.choice([c for c in COMPANIONS if c != w1])
                if issue_count(full, f"{w1} {w2}") or not issue_count(full, w1):
                    continue
                instruction = rng.choice([
                    f"Is there an open issue about {w1} {w2} in {full}? Link it.",
                    f"Has anyone reported {w1} {w2} problems in {full}? Link up to 3 open issues.",
                    f"Find open issues in {full} about {w1} {w2} and link them."])
                add("retry", org, instruction, f"{GH}/{full}/issues", [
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
        for repo in rng.sample(data[org], len(data[org])):
            full, dates = repo["full"], repo["merged"]
            if merged >= 2:
                break
            for d in (5, 7, 10, 14, 21, 30, 45, 60):
                since = (today - timedelta(days=d)).isoformat()
                n = sum(m >= since for m in dates)
                if 26 <= n <= 45 and (len(dates) < 100 or dates[0] < since):
                    explicit = rng.random() < 0.3
                    query = f"merged:>={since}" if explicit else f"merged:>=@today-{d}d"
                    window = f"since {since}" if explicit else f"in the last {d} days"
                    add("merged", org, rng.choice([
                        f"Which pull requests were merged into {full} {window}?",
                        f"How many pull requests were merged into {full} {window}? List them.",
                        f"List every pull request merged in {full} {window}."]),
                        f"{GH}/{full}/pulls", [
                        {"op": "fill", "target": {"name": "^Search pull requests$"}, "text": f"is:pr is:merged {query}", "submit": True},
                        {"op": "extract", "target": {"url": rf"{GH}/{full}/pull/\d+"}, "state": "merged", "pages": 3},
                        {"op": "finish", "from_records": True,
                         "answer_template": "{n} pull requests were merged into " + f"{full} {window}.",
                         "none_if": r"# 0 results", "none_answer": f"None: no pull request was merged into {full} {window}."}],
                        record_type="pull_request", expected_merged={"repo": full, **({"since": since} if explicit else {"days": d})})
                    merged += 1
                    break
    return tasks, plans


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assert not EVAL_ORGS & set(ORGS)
    tasks, plans = generate(fetch(args.refresh), random.Random(args.seed), date.today())
    target = ROOT / "tasks/github"
    for old in target.glob("g9-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    all_plans = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g9-")}
    path.write_text(json.dumps({**all_plans, **plans}, indent=1, ensure_ascii=False) + "\n")
    print(len(tasks), "tasks", Counter(n.rsplit("-", 2)[-2] for n in tasks))


if __name__ == "__main__":
    main()
