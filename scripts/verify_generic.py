"""Check g2-*/g3-* demonstrations (scripts/generate_generic_tasks.py, generate_usecase_tasks.py) and mark the good ones reviewed.

    python scripts/verify_generic.py [--mark] [NAME ...]   (default: every g2 episode)

Each task says how it is checked, as tasks/eval does (``judge`` in eval_tasks.py): expected
records, an expected final URL, expected answer substrings or an expected status. Besides:
  verify_commits            : complete, exactly ``count`` records, every SHA on the branch (API)
  expected_answer_from_page : the answer equals the API's open-issue count (or its "1.2k" form)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_tasks import judge  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def api(path, tries=6):
    """GitHub API JSON; the search API allows 30 requests a minute, so wait and retry."""
    for attempt in range(tries):
        out = subprocess.run(["gh", "api", path], capture_output=True, text=True)
        if out.returncode == 0:
            return json.loads(out.stdout)
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(f"gh api {path}: {out.stderr.strip()}")


def short(n):
    return str(n) if n < 1000 else f"{n / 1000:.1f}".rstrip("0").rstrip(".") + "k"


def check(task, episode):
    if "verify_commits" in task:
        spec = task["verify_commits"]
        shas = {c["sha"] for c in api(f"repos/{spec['repo']}/commits?per_page=100")}
        got = [r["sha"] for r in episode["records"]]
        ok = episode["status"] == "complete" and len(got) == spec["count"] and set(got) <= shas
        return ok, f"{len(got)} commits, {len(set(got) - shas)} not on the branch"
    if task.get("expected_answer_from_page"):
        repo = task["instruction"].split(" have?")[0].split()[-1].rstrip("?")
        total = api(f"search/issues?q=repo:{repo}+type:issue+state:open")["total_count"]
        answer = (episode.get("answer") or "").replace(",", "")
        ok = episode["status"] == "complete" and answer in (str(total), short(total))
        return ok, f"answer {answer!r}, API {total}"
    return judge(task, episode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mark", action="store_true")
    parser.add_argument("names", nargs="*")
    args = parser.parse_args()
    names = args.names or sorted(p.stem for g in ("g2-*.json", "g3-*.json", "g3b-*.json", "g4-*.json", "g5-*.json", "g6-*.json", "g7-*.json", "g8-*.json", "g9-*.json", "g10-*.json", "g11-*.json") for p in (ROOT / "tasks/github").glob(g))
    passed = failed = missing = 0
    for name in names:
        path = ROOT / "data/episodes" / f"{name}-001.json"
        if not path.exists():
            missing += 1
            continue
        task = json.loads((ROOT / "tasks/github" / f"{name}.json").read_text())
        episode = json.loads(path.read_text())
        ok, summary = check(task, episode)
        if ok:
            passed += 1
            if args.mark and not episode.get("reviewed"):
                episode["reviewed"] = True
                episode["review"] = "verify_generic.py against the GitHub API"
                path.write_text(json.dumps(episode, indent=2, ensure_ascii=False) + "\n")
        else:
            failed += 1
            print(f"FAIL {name}: {episode['status']} {episode.get('error') or ''} | {summary}".replace("\n", " "))
    print(f"{passed} passed, {failed} failed, {missing} not recorded")


if __name__ == "__main__":
    main()
