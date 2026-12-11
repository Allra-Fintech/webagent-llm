"""Dataset for continuing from the previous version's adapter (init_adapter).

train = the rows the new build added (lines absent from the old build) plus a
seeded sample of the other new-build rows, `--replay` times as many, so the
warm start learns the delta without drifting from what it already does.
validation/test and the manifest are copied from the new build unchanged, so
`webagent select` and the eval suite compare against the full-run versions.

    python scripts/make_continue_data.py --old data/processed-v23 --new data/processed-v24 --output data/processed-v24-cont
"""
import argparse
import json
import random
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--old", required=True, help="build the previous adapter was trained on")
parser.add_argument("--new", required=True, help="full build for this version")
parser.add_argument("--output", required=True)
parser.add_argument("--replay", type=float, default=10.0, help="replayed rows per added row")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

old = set(Path(args.old, "train.jsonl").read_text().splitlines())
new = Path(args.new, "train.jsonl").read_text().splitlines()
added = [line for line in new if line not in old]
rest = [line for line in new if line in old]
if not added:
    raise SystemExit("The new build adds no training rows")
rng = random.Random(args.seed)
replayed = rng.sample(rest, min(len(rest), round(len(added) * args.replay)))
rows = added + replayed
rng.shuffle(rows)

out = Path(args.output)
out.mkdir(parents=True, exist_ok=True)
(out / "train.jsonl").write_text("\n".join(rows) + "\n")
for name in ("validation.jsonl", "test.jsonl"):
    shutil.copy(Path(args.new, name), out / name)
manifest = json.loads(Path(args.new, "manifest.json").read_text())
manifest["continue"] = {"old": args.old, "new": args.new, "added": len(added), "replayed": len(replayed),
                        "replay": args.replay, "seed": args.seed}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(f"added {len(added)} + replayed {len(replayed)} = {len(rows)} train rows -> {out}")
