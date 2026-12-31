"""Generate batch g19 for v37: what v36 got wrong (eval of 2026-12-31).

    python scripts/generate_g19_tasks.py [--seed 37] [--refresh]
    python scripts/generate_g19_tasks.py --derive      # after recording and verifying the g19 "all" lists

  prefix : name filters with many matches ("excalidraw-": v36 took 10 of 13, all on one page). Organizations whose
           repositories share a prefix (PREFIX_ORGS). They are not groups of their own: a new group would reshuffle
           the train/validation/test split, so each borrows a training organization's group.
  all    : every repository of those organizations; --derive filters the verified episodes into syn19-*.json.
  deep   : a pull request or issue named by the last words of its title, below the first results of the search
           (named-2: it was result 16, on the second window; v36 scrolled past it and paged on for 30 steps).
  here   : the same on the open list itself, items 12-24: scroll and click, no search.
  zero   : compare repositories of which one has no open pull request or issue: its tab shows no number
           (uc4-pallets-three: v36 and v35 copied a number from another repository).

Training tasks go to tasks/github/g19-*.json with their plans; the eval organizations give deep, here, zero and prefix
as tasks/eval/{deep,here,zero,prefix}-*.json. API facts are cached in data/raw/gen19-facts.json.
"""
import argparse
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote

from augment_filters import candidates, derive, is_every, name as repo_name, org_of
from generate_g15_tasks import CONVENTIONAL, OPEN, PLAIN, STOP, oneline
from generate_g18_tasks import graphql
from generate_generic_tasks import GH
from generate_phase2_tasks import PHRASE, UC4, join, note_step
from generate_tasks import ALL, CONTAINS, EVAL_ORGS, FIELDS, ORGS, PREFIX, ROOT, matches

from webagent.outline import elements, render

CACHE = ROOT / "data/raw/gen19-facts.json"
PREFIX_ORGS = ("actions babel eslint-community fastify koajs mochajs postcss prettier pytest-dev reduxjs rollup "
               "testing-library tree-sitter tree-sitter-grammars vuejs webpack-contrib").split()
CAPS = {"deep": 5, "here": 4, "zero": 5}
EVAL_CAPS = {"deep": 4, "here": 4, "zero": 4}
REPOS = """query($o:String!){organization(login:$o){repositories(first:60,privacy:PUBLIC,isFork:false,isArchived:false,
 orderBy:{field:STARGAZERS,direction:DESC}){nodes{nameWithOwner hasIssuesEnabled issues(states:OPEN){totalCount}
 pullRequests(states:OPEN){totalCount}}}}}"""
TITLES = """query($o:String!,$n:String!){repository(owner:$o,name:$n){
 pull:pullRequests(first:100,orderBy:{field:CREATED_AT,direction:DESC}){nodes{number title state}}
 issue:issues(first:100,orderBy:{field:CREATED_AT,direction:DESC}){nodes{number title state}}}}"""
NAMES = """query($o:String!,$c:String){organization(login:$o){repositories(first:100,after:$c,privacy:PUBLIC){
 pageInfo{hasNextPage endCursor} nodes{name url description}}}}"""


def tail(rng, title):
    """The last 3-5 plain words of a title, not starting on a word like "of"; None when there are none."""
    words = CONVENTIONAL.sub("", title).strip().rstrip(".").split()
    good = [w for n in (3, 4, 5) if len(words) > n for w in [words[-n:]]
            if all(PLAIN.fullmatch(x) for x in w) and w[0].lower() not in STOP and " ".join(w) in title]
    return " ".join(rng.choice(good)) if good else None


def deep_items(full, kind, items, rng):
    """Items named by their last words that the web search (newest first) lists as result 8-24 of its first page."""
    shown = {i["number"] for i in [i for i in items if i["state"] == "OPEN"][:25]}
    pool = [(i, w) for i in items if i["number"] not in shown for w in [tail(rng, i["title"])] if w]
    pool = rng.sample(pool, min(24, len(pool)))
    found = []
    for at in range(0, len(pool), 8):
        part = pool[at:at + 8]
        q = "is:pr" if kind == "pull" else "is:issue"
        body = " ".join(f's{n}:search(type:ISSUE,first:25,query:{json.dumps(f"repo:{full} {q} {w} sort:created-desc")})'
                        "{nodes{... on PullRequest{number title} ... on Issue{number title}}}" for n, (_, w) in enumerate(part))
        data = graphql("query{" + body + "}")
        for n, (item, words) in enumerate(part):
            results = data[f"s{n}"]["nodes"]
            rank = next((k for k, r in enumerate(results, 1) if r.get("number") == item["number"]), 0)
            if 8 <= rank <= 24 and sum(words.lower() in oneline(r.get("title", "")).lower() for r in results) == 1:
                found.append({"number": item["number"], "words": words, "rank": rank})
    return found


def org_facts(org):
    rng = random.Random(org)
    repos = [{"full": r["nameWithOwner"], "issues": r["issues"]["totalCount"] if r["hasIssuesEnabled"] else None,
              "pulls": r["pullRequests"]["totalCount"]} for r in graphql(REPOS, o=org)["organization"]["repositories"]["nodes"]
             if not r["nameWithOwner"].split("/")[1].startswith(".")]
    for r in repos[:8]:
        owner, name = r["full"].split("/")
        titles = graphql(TITLES, o=owner, n=name)["repository"]
        for kind in ("pull", "issue"):
            items = [{**i, "title": oneline(i["title"])} for i in titles[kind]["nodes"]]
            r[kind + "_open"] = [{"number": i["number"], "title": i["title"]} for i in items if i["state"] == "OPEN"][:25]
            r[kind + "_deep"] = deep_items(r["full"], kind, items, rng) if len(items) >= 60 and (kind == "pull" or r["issues"]) else []
    return repos


def org_names(org):
    out, cursor = [], None
    while True:
        page = graphql(NAMES, o=org, **({"c": cursor} if cursor else {}))["organization"]["repositories"]
        out += [{"name": r["name"], "url": r["url"], "description": oneline(r["description"]) or None} for r in page["nodes"]]
        if not page["pageInfo"]["hasNextPage"]:
            return out
        cursor = page["pageInfo"]["endCursor"]


def fetch(refresh):
    if CACHE.exists() and not refresh:
        return json.loads(CACHE.read_text())
    facts, names = [*ORGS, *sorted(EVAL_ORGS)], [*PREFIX_ORGS, *sorted(EVAL_ORGS)]
    with ThreadPoolExecutor(6) as pool:
        data = {"repos": dict(zip(facts, pool.map(org_facts, facts))), "names": dict(zip(names, pool.map(org_names, names)))}
    CACHE.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return data


def family_tasks(org, repos, rng):
    """Yield (family, instruction, start, steps, check) for one organization."""
    for r in repos:
        home = f"{GH}/{r['full']}"
        for kind, path, q in (("pull", "pulls", "is:pr"), ("issue", "issues", "is:issue")):
            for item in r.get(kind + "_deep", []):
                url = re.escape(f"{home}/{'pull' if kind == 'pull' else 'issues'}/{item['number']}")
                yield "deep", rng.choice(OPEN[kind]).format(item["words"]), f"{home}/{path}", [
                    {"op": "scan"}, {"op": "navigate", "url": f"{home}/{path}?q={quote(q + ' ' + item['words'])}"},
                    {"op": "click", "target": {"url": url, "role": "link"}}, {"op": "finish"}], {"expected_url": url}
            shown = r.get(kind + "_open", [])
            for item in shown[11:23]:  # newer items push it down: stay off the page's end
                words = tail(rng, item["title"])
                if words and sum(words.lower() in s["title"].lower() for s in shown) == 1:
                    url = re.escape(f"{home}/{'pull' if kind == 'pull' else 'issues'}/{item['number']}")
                    yield "here", rng.choice(OPEN[kind]).format(words), f"{home}/{path}", [
                        {"op": "click", "target": {"url": url, "role": "link"}}, {"op": "finish"}], {"expected_url": url}
    for fact_set in (["pulls"], ["pulls"], ["issues"], ["issues", "pulls"], ["issues", "pulls"]):
        fact = rng.choice(fact_set)
        usable = [r for r in repos if r["issues"] is not None]
        none = [r for r in usable if r[fact] == 0]
        some = [r for r in usable if all(r[f] >= 2 for f in fact_set)]
        for _ in range(2):
            if not none or not some:
                break
            group = rng.sample(some, min(len(some), rng.choice([1, 2, 2]))) + [rng.choice(none)]
            rng.shuffle(group)
            fulls = [r["full"] for r in group]
            start = rng.choice([f"{GH}/{org}", f"{GH}/{fulls[0]}"])
            steps = [s for full in fulls for s in ({"op": "navigate", "url": f"{GH}/{full}"}, note_step(full, fact_set))]
            steps = steps[1:] if start == steps[0]["url"] else steps
            text = rng.choice(UC4).format(repos=join(fulls), facts=join([PHRASE[f] for f in fact_set]) if len(fact_set) > 1
                                          else PHRASE[fact_set[0]])
            yield "zero", text, start, [*steps, {"op": "finish", "from_notes": True, "answer_template": "{notes}"}], \
                {"expected_compare": {"repos": fulls, "facts": fact_set}}


def collect(data, orgs, caps, rng, existing):
    for org in orgs:
        made = list(family_tasks(org, data["repos"][org], rng))
        rng.shuffle(made)
        count = Counter()
        for family, text, start, steps, check in made:
            if count[family] < caps[family] and (text, start) not in existing:
                existing.add((text, start))
                count[family] += 1
                yield org, family, count[family], text, start, steps, check


def dense(names, rng, most=60):
    """Filters with many matches: whole first words with their separator, and prefixes cut inside the next word."""
    lower, found = [n.lower() for n in names], set()
    for n in lower:
        m = re.match(r"[^-_.]{2,}[-_.]", n)
        if m:
            found |= {("prefix", m[0]), ("prefix", m[0][:-1]), ("prefix", n[:m.end() + rng.randint(1, 2)])}
        for part in re.split(r"[-_.]", n)[1:]:
            if len(part) >= 4:
                found.add(("contains", part))
    sized = [(k, v, len(matches(names, k, v))) for k, v in sorted(found)]
    return [c for c in sized if 4 <= c[2] <= most and c[2] < len(names)]


def pick_dense(names, rng):
    pool = dense(names, rng)
    big = sorted((c for c in pool if c[0] == "prefix" and c[1][-1] in "-_."), key=lambda c: -c[2])[:2]
    rest = [c for c in pool if c not in big]
    rng.shuffle(rest)
    rest.sort(key=lambda c: c[0] != "prefix")
    return (big + rest[:2] + [c for c in rest[2:] if c[0] == "contains"][:1])[:5]


def list_start(rng, org):
    return rng.choice([(f"{GH}/{org}", {"nav": True}), (f"{GH}/orgs/{org}/repositories", {})])


def with_urls(episode):
    """augment_filters.derive reads each extracted record's URL; version 3 episodes store the link's element ID."""
    for step in episode["steps"]:
        if step["action"]["type"] == "extract" and "url" not in step["action"]["records"][0]:
            links = elements(render(step["snapshot"], step["window"]))
            for record in step["action"]["records"]:
                record["url"] = links[record["ref"]]["url"]
    return episode


def as_recorded(out, source):
    """A version 3 copy as the runtime would have stored it: ref-only extracts, and the source's own records."""
    if out["version"] == 3:
        stored = {r["url"].rstrip("/"): r for r in source["records"]}
        records = []
        for step in out["steps"]:
            step["records_before"] = list(records)
            if step["action"]["type"] == "extract":
                records += [stored[r["url"].rstrip("/")] for r in step["action"]["records"]]
                step["action"]["records"] = [{k: v for k, v in r.items() if k != "url"} for r in step["action"]["records"]]
        out["records"] = records
    return out


def derive_all():
    """Filtered copies of the verified "every repository" lists: many filters per g19 organization, a few more for the
    earlier ones. augment_filters.py itself is not rerun: more source files would shift its random choices and
    rewrite the earlier syn-*.json."""
    folder, sources, asked = ROOT / "data/episodes", {}, set()
    for old in folder.glob("syn19-*.json"):
        old.unlink()
    for path in sorted(folder.glob("*.json")):
        episode = json.loads(path.read_text())
        org = org_of(episode) if episode.get("reviewed") and episode.get("records") else None
        if not org or org.lower() in EVAL_ORGS or episode["group"] in EVAL_ORGS or episode.get("record_type", "repository") != "repository":
            continue
        asked |= {(org.lower(), v.lower()) for v in re.findall(r'"([^"]+)"', episode["task"])}
        if not path.name.startswith("syn") and is_every(episode) and len(episode["records"]) >= 8:
            sources[org.lower()] = (path, episode, org)  # one per organization
    written = Counter()
    for key, (path, episode, org) in sorted(sources.items()):
        rng = random.Random("derive " + key)
        names = [repo_name(r) for r in episode["records"]]
        new = path.name.startswith("g19-")
        many = [c for c in dense(names, rng) if (key, c[1]) not in asked]
        few = [c for c in candidates(names, rng) if (key, c[1]) not in asked and c not in many]
        rng.shuffle(many)
        many.sort(key=lambda c: c[0] != "prefix")
        rng.shuffle(few)
        for i, (kind, value, hits) in enumerate(many[:10 if new else 4] + few[:3 if new else 1], 1):
            text = rng.choice(PREFIX if kind == "prefix" else CONTAINS).format(org=org, v=value) + " " + rng.choice(FIELDS)
            out = as_recorded(derive(with_urls(episode), org, kind, value, text), episode)
            assert len(out["records"]) == hits, (path, value, hits, len(out["records"]))
            out["recorder"] = f"synthetic: filtered from verified {path.name} by scripts/generate_g19_tasks.py"
            for field in ("task_file", "review_note"):
                out.pop(field, None)
            (folder / f"syn19-{key}-{i}-001.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
            written[kind if hits >= 4 else kind + " (few)"] += 1
    print(sum(written.values()), "derived episodes from", len(sources), "organizations", dict(written))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--derive", action="store_true")
    args = parser.parse_args()
    if args.derive:
        return derive_all()
    assert not EVAL_ORGS & {*ORGS, *PREFIX_ORGS}
    target, data = ROOT / "tasks/github", fetch(args.refresh)
    existing = {(t.get("instruction"), t.get("start_url")) for p in target.glob("*.json") if not p.name.startswith("g19-")
                for t in [json.loads(p.read_text())]}
    tasks, plans = {}, {}
    for org, family, n, text, start, steps, check in collect(data, ORGS, CAPS, random.Random(args.seed), existing):
        name = f"g19-{org}-{family}-{n}"
        tasks[name] = {"instruction": text, "start_url": start, "domains": ["github.com"], "group": org, **check}
        plans[name] = {"steps": steps}
    rng = random.Random(args.seed + 1)
    for i, org in enumerate(PREFIX_ORGS):
        names, group = [r["name"] for r in data["names"][org]], ORGS[i % len(ORGS)]
        for n, (kind, value, hits) in enumerate(pick_dense(names, rng), 1):
            start, plan = list_start(rng, org)
            tasks[f"g19-{org}-prefix-{n}"] = {
                "instruction": rng.choice(PREFIX if kind == "prefix" else CONTAINS).format(org=org, v=value) + " " + rng.choice(FIELDS),
                "start_url": start, "domains": ["github.com"], "group": group, "filter": [kind, value], "matches": hits}
            plans[f"g19-{org}-prefix-{n}"] = {"org": org, "filter": [kind, value], **plan}
        start, plan = list_start(rng, org)
        tasks[f"g19-{org}-all-1"] = {"instruction": rng.choice(ALL).format(org=org) + " " + rng.choice(FIELDS),
                                     "start_url": start, "domains": ["github.com"], "group": group}
        plans[f"g19-{org}-all-1"] = {"org": org, **plan}
    for old in target.glob("g19-*.json"):
        old.unlink()
    for name, task in tasks.items():
        (target / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")
    path = ROOT / "scripts/demonstrations.json"
    kept = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("g19-")}
    path.write_text(json.dumps({**kept, **plans}, indent=1, ensure_ascii=False) + "\n")

    rng, count = random.Random(args.seed + 2), Counter()
    made = list(collect(data, sorted(EVAL_ORGS), {"deep": 2, "here": 2, "zero": 2}, rng, set()))
    rng.shuffle(made)
    for org, family, _, text, start, steps, check in made:
        if count[family] < EVAL_CAPS[family]:
            count[family] += 1
            save_eval(f"{family}-{count[family]}", f"g19 {family}", text, start, **check)
    for org in ("vitejs", "remix-run", "python-poetry", "pallets"):
        repos = data["names"][org]
        pool = [c for c in dense([r["name"] for r in repos], rng) if c[0] == "prefix" and c[1] not in ("docs-", "excalidraw-")]
        kind, value, hits = max(pool, key=lambda c: (c[1][-1] in "-_", c[2]), default=(None, None, 0))
        if hits:
            count["prefix"] += 1
            save_eval(f"prefix-{count['prefix']}", "g19 prefix: many matches", f"{PREFIX[0].format(org=org, v=value)} {FIELDS[0]}",
                      f"{GH}/{org}", expected=[r for r in repos if r["name"].lower().startswith(value)])
    print(len(tasks), "tasks", dict(Counter(n.rsplit("-", 2)[-2] for n in tasks)), "| eval", dict(count))


def save_eval(name, purpose, text, start, **check):
    task = {"purpose": purpose, "instruction": text, "start_url": start, "domains": ["github.com"], "group": "eval", **check}
    (ROOT / "tasks/eval" / f"{name}.json").write_text(json.dumps(task, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
