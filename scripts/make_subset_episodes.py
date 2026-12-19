"""Make an episode directory with fewer training episodes from long-stable families.

Training time grows with the row count, so families the model has passed for many versions
(filters, organization lists, PR searches, comparisons, commit questions) are cut to a fraction
to leave room for new scenarios. Within a family, episodes are spread over task kinds and
organizations (round robin, in a seeded hash order) so each kind keeps examples from many orgs.
Only episodes in the train split of the reference manifest are dropped, so validation and test
stay the same rows. The output is a directory of symlinks for `webagent data build --source`.

    python scripts/make_subset_episodes.py --manifest data/processed-v28/manifest.json \
        --output data/episodes-v29 --keep 0.35 syn gen g3b g4 g6

v29 (35 %) lost excalidraw-prefix, list-vitejs-projects and uc2-react-router, so v30 cuts less and
keeps list extraction whole: --keep 0.6 g3b g4 g6 --full g4:release
"""
import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def kind(name, family):
    # gen-banksalad-all0-001.json -> "all"; g3b-x-bug-1-001.json -> "bug"; syn-x-0-001.json -> ""
    tokens = name[len(family) + 1:].removesuffix(".json").split("-")[:-1]
    for token in reversed(tokens):
        word = re.sub(r"\d+$", "", token)
        if word and not token.isdigit():
            return word if token is not tokens[0] else ""
    return ""


def org(name, family, k):
    stem = name[len(family) + 1:].removesuffix(".json")
    return stem.split("-" + k)[0] if k else stem.rsplit("-", 2)[0]


def order(items, seed):
    return sorted(items, key=lambda s: hashlib.sha256((seed + s).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--source", default="data/episodes")
    parser.add_argument("--output", required=True)
    parser.add_argument("--keep", type=float, default=0.35)
    parser.add_argument("--seed", default="42")
    parser.add_argument("--full", nargs="*", default=[], help="family:kind buckets kept whole (v29 lost prefix filters and releases at 35%%)")
    parser.add_argument("families", nargs="+")
    args = parser.parse_args()

    entries = json.loads(Path(args.manifest).read_text())["episodes"]
    train = {Path(e["file"]).name for e in entries if e["split"] == "train"}
    names = sorted(p.name for p in Path(args.source).glob("*.json"))
    dropped = set()
    for family in args.families:
        buckets = defaultdict(lambda: defaultdict(list))
        for name in names:
            if name in train and name.startswith(family + "-"):
                k = kind(name, family)
                buckets[k][org(name, family, k)].append(name)
        for k, by_org in sorted(buckets.items()):
            total = sum(len(v) for v in by_org.values())
            want = total if f"{family}:{k}" in args.full else math.ceil(total * args.keep)
            queues = {o: order(v, args.seed) for o, v in by_org.items()}
            kept = []
            while len(kept) < want:
                for o in order(list(queues), args.seed + k):
                    if queues[o] and len(kept) < want:
                        kept.append(queues[o].pop(0))
            dropped.update(n for v in by_org.values() for n in v if n not in kept)
            print(f"{family:5} {k or '-':12} {total:4} -> {want:4}  ({len(by_org)} orgs)")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.json"):
        old.unlink()
    source = Path(args.source).resolve()
    for name in names:
        if name not in dropped:
            (out / name).symlink_to(source / name)
    print(f"{len(names) - len(dropped)} of {len(names)} episodes linked into {out} ({len(dropped)} dropped)")


if __name__ == "__main__":
    main()
