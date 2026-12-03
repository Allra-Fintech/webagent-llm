"""Check scripted demonstrations against the GitHub API and mark the good ones reviewed.

    python scripts/verify_demonstrations.py [--mark] [NAME ...]   (default: every unreviewed episode)

Rules by plan (scripts/demonstrations.json):
  every repository / filter : recorded URL set == API set (filtered the same way)
  limit N / max_pages 1     : count == min(N or 30, total) and every URL belongs to the org
  release                   : recorded URL set == API's first 10 releases
The episode must have finished with status complete. With --mark, passing episodes get
reviewed=true; failing ones are listed and left unreviewed (excluded by data build).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent
PAGE = 30


def norm(url):
    return unquote(url).rstrip("/").lower()


def api(path):
    out = subprocess.check_output(["gh", "api", "--paginate", path, "--jq", ".[] | .html_url"], text=True)
    return [norm(u) for u in out.split()]


def expected(plan, cache):
    if "release" in plan:
        key = "release:" + plan["release"]
        if key not in cache:
            out = subprocess.check_output(["gh", "api", f"repos/{plan['release']}/releases?per_page=10",
                                           "--jq", ".[] | .html_url"], text=True)
            cache[key] = [norm(u) for u in out.split()]
        return cache[key]
    org = plan["org"]
    if org not in cache:
        cache[org] = api(f"orgs/{org}/repos?per_page=100&type=public")
    urls = cache[org]
    if "filter" in plan:
        kind, value = plan["filter"]
        name = lambda u: u.rsplit("/", 1)[1]
        urls = [u for u in urls if (name(u).startswith(value.lower()) if kind == "prefix" else value.lower() in name(u))]
    return urls


def check(episode, plan, cache):
    if episode["status"] != "complete":
        return f"status {episode['status']}: {episode.get('error')}"
    got = [norm(r["url"]) for r in episode["records"]]
    if len(set(got)) != len(got):
        return "duplicate records"
    want = expected(plan, cache)
    if "limit" in plan or "max_pages" in plan:
        size = min(plan.get("limit") or PAGE, len(want))
        if len(got) != size:
            return f"{len(got)} records, expected {size}"
        stray = set(got) - set(want)
        return f"not in org: {sorted(stray)[:3]}" if stray else None
    if set(got) != set(want):
        return f"missing {sorted(set(want) - set(got))[:3]} extra {sorted(set(got) - set(want))[:3]}"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mark", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    plans = json.loads((ROOT / "scripts/demonstrations.json").read_text())
    cache, failed, passed = {}, [], 0
    for name in args.names or sorted(plans):
        path = ROOT / "data/episodes" / f"{name}-001.json"
        if not path.exists():
            continue
        episode = json.loads(path.read_text())
        if not args.names and episode.get("reviewed"):
            continue
        problem = check(episode, plans[name], cache)
        if problem:
            failed.append(name)
            print(f"FAIL {name}: {problem}")
            continue
        passed += 1
        if args.mark and not episode.get("reviewed"):
            episode["reviewed"] = True
            episode["recorder"] = episode.get("recorder", "") + "; verified against the GitHub API (scripts/verify_demonstrations.py)"
            path.write_text(json.dumps(episode, indent=2, ensure_ascii=False) + "\n")
    print(f"{passed} passed, {len(failed)} failed" + (f": {' '.join(failed)}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
