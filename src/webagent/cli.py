import argparse
import json
from pathlib import Path
from .agent import run, save_episode
from .policy import HTTPPolicy
from .record import GuidedRecorder


def main():
    parser = argparse.ArgumentParser(description="Collect, train, evaluate and run a local website agent")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "record"):
        p = sub.add_parser(name)
        p.add_argument("--task", required=True, help="Task JSON file")
        p.add_argument("--output", required=True)
        p.add_argument("--max-steps", type=int, default=30)
        p.add_argument("--headed", action="store_true")
        if name == "run":
            p.add_argument("--endpoint", default="http://localhost:8080/v1/chat/completions")
            p.add_argument("--model", default="local")
            p.add_argument("--history", action=argparse.BooleanOptionalAction, default=True,
                        help="show the model its previous actions (v27 on); --no-history for v26 and earlier")
            p.add_argument("--session", nargs="?", const="default",
                           help="read as the signed-in user saved by `webagent login` (episode is never training data)")
    p = sub.add_parser("login", help="Sign in by hand in a visible browser and save the session for --session")
    p.add_argument("--url", default="https://github.com/login")
    p.add_argument("--session", help="where to save it (default ~/.config/webagent/github-session.json)")
    p = sub.add_parser("data")
    p.add_argument("operation", choices=["validate", "build"])
    p.add_argument("--source", default="data/episodes")
    p.add_argument("--output", default="data/processed")
    p.add_argument("--seed", default="42")
    p = sub.add_parser("train")
    p.add_argument("--config", default="configs/train.json")
    p = sub.add_parser("select", help="Score checkpoints by teacher-forced next-action accuracy")
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--dataset", default="data/processed/validation.jsonl")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--output")
    p = sub.add_parser("serve")
    p.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    p.add_argument("--adapter")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--quantize", action="store_true")
    p = sub.add_parser("export")
    p.add_argument("--adapter", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("evaluate")
    p.add_argument("--dataset", help="Offline SFT JSONL")
    p.add_argument("--episode", help="Completed runtime episode JSON")
    p.add_argument("--expected", help="Task JSON containing expected records")
    p.add_argument("--endpoint", default="http://localhost:8080/v1/chat/completions")
    p.add_argument("--model", default="local")
    p = sub.add_parser("demo")
    p.add_argument("--output", default="runs/demo/episode.json")
    args = parser.parse_args()
    try:
        if args.command in ("run", "record"):
            from .browser import Browser
            task = json.loads(Path(args.task).read_text())
            policy = GuidedRecorder() if args.command == "record" else HTTPPolicy(args.endpoint, args.model)
            from .browser import DEFAULT_SESSION
            session = getattr(args, "session", None)
            session = DEFAULT_SESSION if session == "default" else session
            with Browser(task["domains"], args.headed, session) as browser:
                browser.open(task["start_url"])
                episode = run(browser, policy, task["instruction"], task["domains"], args.max_steps, task["group"],
                              task.get("record_type"), history=getattr(args, "history", False))
            episode["task_file"] = args.task
            if session:
                episode["signed_in"] = True  # data build refuses it: signed-in pages never become training data
            if args.command == "run":
                episode["inference"] = {"endpoint": args.endpoint, "model": args.model}
            save_episode(episode, args.output)
            print(json.dumps({"status": episode["status"], "records": len(episode["records"]), "output": args.output}))
            if episode["status"] != "complete":
                raise SystemExit(1)
        elif args.command == "login":
            from .browser import DEFAULT_SESSION, Browser
            from urllib.parse import urlsplit
            with Browser([urlsplit(args.url).hostname], headed=True) as browser:
                path = browser.login(args.url, args.session or DEFAULT_SESSION)
            print(f"Session saved to {path} (keep it private; delete it to sign out)")
        elif args.command == "data":
            from .data import build, validate_episode
            from .legacy import upgrade
            if args.operation == "build":
                print(json.dumps(build(args.source, args.output, args.seed)))
            else:
                paths = sorted(Path(args.source).glob("*.json"))
                if not paths:
                    raise ValueError("No episode JSON files found")
                for path in paths:
                    validate_episode(upgrade(json.loads(path.read_text())))
                print(f"Validated {len(paths)} episodes")
        elif args.command == "train":
            from .training import train
            train(args.config)
        elif args.command == "select":
            from .training import select
            summary = select(args.checkpoints, args.dataset, args.max_length, args.output)
            print(json.dumps({"best": summary["best"]}))
        elif args.command == "serve":
            from .server import serve
            serve(args.model, args.adapter, args.port, args.quantize)
        elif args.command == "export":
            from .training import export
            export(args.adapter, args.output)
        elif args.command == "evaluate":
            from .evaluation import offline, score_records
            if args.dataset and not args.episode:
                report = offline(args.dataset, HTTPPolicy(args.endpoint, args.model))
            elif args.episode and args.expected and not args.dataset:
                episode = json.loads(Path(args.episode).read_text())
                expected = json.loads(Path(args.expected).read_text())["expected"]
                report = score_records(episode["records"], expected, episode.get("record_type"))
                report["task_success"] = episode["status"] == "complete" and report["exact_records"]
            else:
                raise ValueError("Use --dataset OR --episode with --expected")
            print(json.dumps(report, indent=2))
        elif args.command == "demo":
            from .demo import demo
            episode = demo()
            save_episode(episode, args.output)
            print(json.dumps({"status": episode["status"], "output": args.output}))
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
