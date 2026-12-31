"""Check g2-*/g3-* demonstrations (scripts/generate_generic_tasks.py, generate_usecase_tasks.py) and mark the good ones reviewed.

    python scripts/verify_generic.py [--mark] [NAME ...]   (default: every g2 episode)

Each task says how it is checked, as tasks/eval does (``judge`` in eval_tasks.py): expected
records, an expected final URL, expected answer substrings or an expected status. Besides:
  verify_commits            : complete, exactly ``count`` records, every SHA on the branch (API)
  verify_first_page         : complete, the records are every such item on the list's first page (all its outline
                              windows), and the API has them (commits on the branch, open issues/PRs, releases)
  verify_latest_commits     : the answer links exactly the first ``count`` commits of the page, in order, and
                              they are among the branch's latest commits (API)
  expected_answer_from_page : the answer equals the API's open-issue count (or its "1.2k" form)
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_tasks import judge  # noqa: E402
from generate_g12_tasks import item_url  # noqa: E402
from webagent.outline import elements, render  # noqa: E402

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


def page_items(snapshot, repo, kind):
    """URLs of the list items in every outline window of a page, in page order."""
    found, window = {}, 0
    while True:
        view = render(snapshot, window)
        for item in elements(view).values():
            if item["url"] and re.fullmatch(item_url(repo, kind), item["url"], re.I):
                found[item["url"].rstrip("/")] = True
        window += 1
        if window >= view["windows"]:
            return list(found)


def on_github(repo, kind):
    """Ids the API lists now: recent commit SHAs, open issue/PR numbers, release tags."""
    if kind == "commit":
        return {c["sha"] for c in api(f"repos/{repo}/commits?per_page=100")}
    if kind == "release":
        return {r["tag_name"] for r in api(f"repos/{repo}/releases?per_page=100")}
    path = "pulls" if kind == "pull_request" else "issues"
    return {str(i["number"]) for i in api(f"repos/{repo}/{path}?state=open&per_page=100")}


def check(task, episode):
    if not episode["steps"]:
        return False, "no steps recorded"
    if "verify_first_page" in task:
        spec = task["verify_first_page"]
        page = page_items(episode["steps"][-1]["snapshot"], **spec)
        got = [r["url"].rstrip("/") for r in episode["records"]]
        extra = {unquote(u.rsplit("/", 1)[1]) for u in got} - on_github(**spec)
        ok = episode["status"] == "complete" and bool(got) and got == page and not extra
        return ok, f"{len(got)} records, {len(page)} on the page, not in the API {sorted(extra)[:5]}"
    if "verify_latest_commits" in task:
        spec = task["verify_latest_commits"]
        page = page_items(episode["steps"][-1]["snapshot"], spec["repo"], "commit")[:spec["count"]]
        linked = re.findall(r"https://github\.com/[^/\s]+/[^/\s]+/commit/[0-9a-f]{40}", episode.get("answer") or "")
        ok = episode["status"] == "complete" and len(page) == spec["count"] and linked == page \
            and {u[-40:] for u in linked} <= on_github(spec["repo"], "commit")
        return ok, f"answer {episode.get('answer')!r}"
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
    names = args.names or sorted(p.stem for g in ("g2-*.json", "g3-*.json", "g3b-*.json", "g4-*.json", "g5-*.json", "g6-*.json", "g7-*.json", "g8-*.json", "g9-*.json", "g10-*.json", "g11-*.json", "g12-*.json", "g13-*.json", "g14-*.json", "g15-*.json", "g16-*.json", "g17-*.json", "g18-*.json", "g19-*.json") for p in (ROOT / "tasks/github").glob(g))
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
