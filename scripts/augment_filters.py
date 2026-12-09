"""Derive name-filter episodes from verified "every repository" episodes, without a browser.

    python scripts/augment_filters.py [--per-episode 2] [--seed 11] [--dry-run]

Why: the model matched name prefixes token by token. With "excalidraw-" it only found
excalidraw-embed (tokens `-|embed`) and skipped excalidraw-libraries (`-lib|raries`), while
"excalidraw" found all 14. Prefixes cut at arbitrary characters teach matching by characters.

Each source episode already saw every repository page, so a filtered episode is the same
steps with the extract records filtered by name; extracts left empty are dropped (the next
step observes the same page). Records are exact by construction: the source episodes were
checked against the GitHub API. Output: data/episodes/syn-<source>-<i>-001.json, same group
as the source, reviewed=true with the source named in `recorder`.
"""
import argparse
import copy
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from generate_tasks import CONTAINS, EVAL_ORGS, FIELDS, PREFIX  # noqa: E402

FILTERED = re.compile(r'"|\bfirst\b|\bpage\b|\bonly\b|\bfirst\b|\bjust\b', re.I)
EVERY = re.compile(r"\b(every|all|complete list)\b", re.I)


def name(record):
    return record["url"].rstrip("/").rsplit("/", 1)[1]


def org_of(episode):
    urls = [r["url"] for r in episode["records"]]
    orgs = {u.rstrip("/").split("/")[3] for u in urls}
    return orgs.pop() if len(orgs) == 1 else None


def is_every(episode):
    return (episode.get("reviewed") and episode.get("status") == "complete"
            and (episode.get("record_type") or "repository") == "repository"
            and EVERY.search(episode["task"]) and not FILTERED.search(episode["task"]))


def candidates(names, rng):
    """(kind, value) filters cut at arbitrary characters, with 1..most matches, not the whole list."""
    lower = [n.lower() for n in names]
    most = max(2, int(len(names) * 0.6))
    found = set()
    for n in lower:
        for sep in "-_.":  # through the first separator, e.g. "excalidraw-"
            if sep in n[1:-1]:
                found.add(("prefix", n[:n.index(sep, 1) + 1]))
        for _ in range(3):
            if len(n) >= 3:
                found.add(("prefix", n[:rng.randint(2, min(8, len(n) - 1))]))
            if len(n) >= 5:
                size = rng.randint(3, min(8, len(n) - 1))
                at = rng.randint(1, len(n) - size)
                found.add(("contains", n[at:at + size]))
    good = []
    for kind, value in sorted(found):
        if not value.strip("-_."):
            continue
        hit = [n for n in lower if (n.startswith(value) if kind == "prefix" else value in n)]
        if 1 <= len(hit) <= most and len(hit) < len(names):
            good.append((kind, value, len(hit)))
    return good


def derive(episode, org, kind, value, instruction):
    keep = (lambda n: n.lower().startswith(value)) if kind == "prefix" else (lambda n: value in n.lower())
    out = copy.deepcopy(episode)
    out["task"] = instruction
    steps, records = [], {}
    for step in episode["steps"]:
        step = copy.deepcopy(step)
        step["records_before"] = list(records.values())
        action = step["action"]
        if action["type"] == "extract":
            chosen = [r for r in action["records"] if keep(name(r))]
            if not chosen:
                continue
            action["records"] = chosen
            for r in chosen:  # final records carry the page they came from, as the recorder stores them
                records[r["url"].rstrip("/")] = dict(r, source_url=step["snapshot"]["url"])
        steps.append(step)
    out["steps"] = steps
    out["records"] = list(records.values())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-episode", type=int, default=2)
    parser.add_argument("--min-records", type=int, default=8)
    parser.add_argument("--sep-extra", type=int, default=2)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rng = random.Random(args.seed)
    whole_rng = random.Random(args.seed + 1)  # separate streams keep earlier syn-* episodes unchanged
    sep_rng = random.Random(args.seed + 2)
    first_rng = random.Random(args.seed + 3)
    written = 0
    for path in sorted((ROOT / "data/episodes").glob("*.json")):
        if path.name.startswith("syn-"):
            continue
        episode = json.loads(path.read_text())
        if not is_every(episode) or len(episode["records"]) < args.min_records:
            continue
        org = org_of(episode)
        if not org or org in EVAL_ORGS or episode["group"] in EVAL_ORGS:
            continue
        names = [name(r) for r in episode["records"]]
        pool = candidates(names, rng)
        rng.shuffle(pool)
        # several matches first; favour prefixes, and one separator prefix when there is one
        pool.sort(key=lambda c: c[2] < 2)
        sep = [c for c in pool if c[0] == "prefix" and c[1][-1] in "-_."]
        other = [c for c in pool if c not in sep]
        other.sort(key=lambda c: (c[2] < 2, c[0] != "prefix" and rng.random() < 0.7))
        picks = (sep[:1] + other)[:args.per_episode]
        # A whole name that other names contain ("react" vs "react-router"): v11/v12 extracted
        # remix-run/react again on the last page instead of finishing.
        lower = [n.lower() for n in names]
        whole = []
        for n in sorted(set(lower)):
            hits = sum(n in m for m in lower)
            if 2 <= hits <= max(2, int(len(names) * 0.6)) and hits < len(names):
                whole.append(("contains", n, hits))
        if whole:
            picks += [None] * (args.per_episode - len(picks)) + [whole_rng.choice(whole)]
        # More "<word>-" prefixes: v14 still put 0.9 on a bare "-" token after "excalidraw".
        extra = sorted({c for c in pool if c[0] == "prefix" and c[1][-1] in "-_" and c[2] >= 2} - set(picks[:args.per_episode]))
        sep_rng.shuffle(extra)
        picks += [None] * (args.per_episode + 1 - len(picks)) + extra[:args.sep_extra]
        # The first item on the page matches: v17 skipped excalidraw-libraries (item 1) for "excalidraw-",
        # since the first item (usually the org's main repository) rarely matched in these episodes.
        first = names[0].lower()
        lead = [c for c in candidates(names, first_rng) if (first.startswith(c[1]) if c[0] == "prefix" else c[1] in first)
                and c[2] >= 2 and c not in picks]
        first_pick = first_rng.choice(sorted(lead)) if lead else None
        # v20: "react" missed custom-react-router-framework-example (match mid-name) and "excalidraw-"
        # missed excalidraw-libraries next to excalidraw-libraries-server (one match a prefix of another).
        nested_rng = random.Random(args.seed + 4)
        taken = set(picks) | {first_pick}
        all_c = candidates(names, nested_rng)
        mid = [c for c in all_c if c[0] == "contains" and c[2] >= 2 and c not in taken
               and any(c[1] in n and not n.startswith(c[1]) for n in lower)
               and any(n.startswith(c[1]) for n in lower)]
        nested = [c for c in all_c if c[0] == "prefix" and c[2] >= 2 and c not in taken
                  and any(a != b and b.startswith(a) for a in lower for b in lower if a.startswith(c[1]) and b.startswith(c[1]))]
        mid_pick = nested_rng.choice(sorted(mid)) if mid else None
        nested_pick = nested_rng.choice(sorted(nested)) if nested else None
        source = path.stem.removesuffix("-001")
        for i, pick in [*enumerate(picks), (9, first_pick), (7, mid_pick), (8, nested_pick)]:
            if pick is None:
                continue
            kind, value, hits = pick
            pick_rng = (rng if i < args.per_episode else whole_rng if i == args.per_episode else
                        first_rng if i == 9 else nested_rng if i in (7, 8) else sep_rng)
            template = pick_rng.choice(PREFIX if kind == "prefix" else CONTAINS)
            instruction = template.format(org=org, v=value) + " " + pick_rng.choice(FIELDS)
            derived = derive(episode, org, kind, value, instruction)
            assert len(derived["records"]) == hits, (path, value, hits, len(derived["records"]))
            derived["recorder"] = f"synthetic: filtered from verified {path.name} by scripts/augment_filters.py"
            derived.pop("task_file", None)
            derived.pop("review_note", None)
            target = ROOT / "data/episodes" / f"syn-{source}-{i}-001.json"
            print(f"{target.name}: {kind} {value!r} -> {hits}")
            if not args.dry_run:
                target.write_text(json.dumps(derived, indent=2, ensure_ascii=False) + "\n")
            written += 1
    print(f"{written} episodes" + (" (dry run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
