"""Run every task that has an ``expected`` array against a model and print a scorecard.

    python scripts/eval_tasks.py --endpoint http://HOST:PORT/v1/chat/completions [--tasks tasks/eval] [--headed]

tasks/eval/ holds instruction-following checks (filters, limits, a different org
than the start page, another record type) on organizations kept out of training.
Episodes are saved under --output (default runs/eval/<timestamp>/) for inspection.
"""
import argparse
import json
import re
from datetime import datetime
from pathlib import Path

from webagent.agent import run, save_episode
from webagent.browser import Browser
from webagent.evaluation import score_records
from webagent.outline import elements, render
from webagent.policy import HTTPPolicy
from webagent.schemas import identity, schema


def first_on_page(episode, task):
    """``expected_first`` tasks ("the first N shown"): the answer is the first N matching links on the
    page the model started on, as it saw them. GitHub reorders repositories as they are pushed, so a
    stored answer goes stale within hours (v15c540/c600 extracted the right five and were scored wrong).
    Descriptions still come from the stored answer when it has the repository."""
    rule = task["expected_first"]
    snapshot = episode["steps"][0]["snapshot"]
    known = {r["url"].rstrip("/"): r for r in task["expected"]}
    found = []
    for window in range(render(snapshot, 0)["windows"]):
        for item in elements(render(snapshot, window)).values():
            url = (item["url"] or "").rstrip("/")
            if item["role"] == "link" and re.fullmatch(rule["pattern"], url) and url not in [f["url"] for f in found]:
                found.append(known.get(url) or {"name": item["name"], "url": url, "description": None})
    return found[:rule["count"]]


def final_url(episode):
    """The page the agent was on when it finished (the last observed one)."""
    return episode["steps"][-1]["snapshot"]["url"] if episode["steps"] else None


def judge(task, episode):
    """(success, summary). A task checks one of: ``expected`` records, ``expected_url`` (a regex the
    final page URL must match: navigation tasks), ``expected_answer`` (substrings the answer must
    contain, case-insensitive) or ``expected_status`` (blocked/failed refusals)."""
    status = episode["status"]
    if "expected_status" in task:
        # Only a finish the model chose counts: a crash (validation error, unreachable server) also ends "failed".
        chosen = bool(episode["steps"]) and episode["steps"][-1]["action"].get("type") == "finish" and not episode["error"]
        return status == task["expected_status"] and chosen, f"expected status {task['expected_status']}"
    if "expected_url" in task:
        url = final_url(episode) or ""
        ok = status == "complete" and re.fullmatch(task["expected_url"], url) is not None
        return ok, f"final page {url}"
    if "expected_answer" in task:
        answer = episode.get("answer") or ""
        missing = [s for s in task["expected_answer"] if s.lower() not in answer.lower()]
        return status == "complete" and not missing, f"answer {answer!r}" + (f"  missing {missing}" if missing else "")
    if task.get("expected_first") and episode["steps"]:
        live = first_on_page(episode, task)
        if [r["url"] for r in live] != [r["url"].rstrip("/") for r in task["expected"]]:
            print(f"   (page order changed since the stored answer; scoring against the page)")
        task["expected"] = live
    record_type = task.get("record_type")
    score = score_records(episode["records"], task["expected"], record_type)
    # Success = finished on its own with exactly the requested set of items. Descriptions can be
    # truncated on the page, so field accuracy is reported separately.
    success = status == "complete" and score["precision"] == 1.0 and score["recall"] == 1.0
    label = schema(record_type)["label"]
    expected_urls = {identity(r, record_type) for r in task["expected"]}
    got_urls = {identity(r, record_type) for r in episode["records"]}
    missed = [str(r.get(label)) for r in task["expected"] if identity(r, record_type) not in got_urls]
    extracted = ", ".join(("" if identity(r, record_type) in expected_urls else "✗") + str(r.get(label))
                          for r in episode["records"]) or "(none)"
    return success, (f"got {len(episode['records'])}/{len(task['expected'])}  P {score['precision']:.2f}  "
                     f"R {score['recall']:.2f}  fields {score['field_accuracy']:.2f}\n   extracted: {extracted}"
                     + (f"\n   missed:    {', '.join(missed)}" if missed else ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model", default="local")
    parser.add_argument("--tasks", default="tasks/eval")
    parser.add_argument("--output")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--headed", action="store_true")
    parser.add_argument("names", nargs="*", help="task file stems to run (default: all)")
    args = parser.parse_args()
    output = Path(args.output or f"runs/eval/{datetime.now():%Y%m%d-%H%M%S}")
    paths = [p for p in sorted(Path(args.tasks).glob("*.json")) if not args.names or p.stem in args.names]
    policy = HTTPPolicy(args.endpoint, args.model)
    rows = []
    for path in paths:
        task = json.loads(path.read_text())
        if not any(k in task for k in ("expected", "expected_url", "expected_answer", "expected_status")):
            continue
        with Browser(task["domains"], args.headed) as browser:
            browser.open(task["start_url"])
            episode = run(browser, policy, task["instruction"], task["domains"], args.max_steps,
                          task.get("group", "eval"), task.get("record_type"))
        episode["task_file"] = str(path)
        episode["inference"] = {"endpoint": args.endpoint, "model": args.model}
        save_episode(episode, output / f"{path.stem}.json")
        trace = " ".join(str(s["action"].get("type", "?"))[:1] for s in episode["steps"])
        print(f"\n== {path.stem}  ({task.get('purpose', '')})", flush=True)
        print(f"   instruction: {task['instruction']}")
        print(f"   start: {task['start_url']}   actions: [{trace}]   status: {episode['status']}"
              + (f"   error: {episode['error']}" if episode["error"] else ""))
        success, score = judge(task, episode)
        rows.append((path.stem, episode["status"], success))
        print(f"   {score}  success {success}", flush=True)
    passed = sum(r[2] for r in rows)
    print(f"\n{passed}/{len(rows)} tasks succeeded; episodes in {output}  (actions: c=click e=extract s=scroll f=finish/fill n=navigate; ✗ = not in the expected answer)")


if __name__ == "__main__":
    main()
