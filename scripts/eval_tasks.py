"""Run every task that has an ``expected`` array against a model and print a scorecard.

    python scripts/eval_tasks.py --endpoint http://HOST:PORT/v1/chat/completions [--tasks tasks/eval] [--headed]

tasks/eval/ holds instruction-following checks (filters, limits, a different org
than the start page, another record type) on organizations kept out of training.
Episodes are saved under --output (default runs/eval/<timestamp>/) for inspection.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from webagent.agent import run, save_episode
from webagent.browser import Browser
from webagent.evaluation import score_records
from webagent.policy import HTTPPolicy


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
        if "expected" not in task:
            continue
        with Browser(task["domains"], args.headed) as browser:
            browser.open(task["start_url"])
            episode = run(browser, policy, task["instruction"], task["domains"], args.max_steps,
                          task.get("group", "eval"), task.get("record_type"))
        episode["task_file"] = str(path)
        episode["inference"] = {"endpoint": args.endpoint, "model": args.model}
        save_episode(episode, output / f"{path.stem}.json")
        score = score_records(episode["records"], task["expected"], task.get("record_type"))
        # Success = finished on its own with exactly the requested set of items. Descriptions can be
        # truncated on the page, so field accuracy is reported separately.
        success = episode["status"] == "complete" and score["precision"] == 1.0 and score["recall"] == 1.0
        trace = " ".join(s["action"]["type"][0] for s in episode["steps"])
        rows.append((path.stem, episode["status"], len(task["expected"]), len(episode["records"]),
                     score["precision"], score["recall"], success, trace, episode["error"]))
        print(f"{path.stem:24} {episode['status']:16} expected {len(task['expected']):3}  got {len(episode['records']):3}  "
              f"P {score['precision']:.2f}  R {score['recall']:.2f}  fields {score['field_accuracy']:.2f}  success {success!s:5}  [{trace}]"
              + (f"  {episode['error']}" if episode["error"] else ""), flush=True)
    passed = sum(r[6] for r in rows)
    print(f"\n{passed}/{len(rows)} tasks succeeded; episodes in {output}  (actions: c=click e=extract s=scroll f=finish/fill n=navigate)")


if __name__ == "__main__":
    main()
